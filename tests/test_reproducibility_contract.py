"""Automated reproducibility contract & protocol tests (run via `python -m unittest discover -s tests`)."""
import csv
import io
import json
import re
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import gym
import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import src.compat  # noqa: F401
from src import config_protocol as C
from src.baselines.oracle_dp import solve_dp
from src.datasets import file_sha256, load_scaler, scaler_sha256
from src.models.extractors import get_extractor
from src.physics_numpy import transition


class TestReproducibilityContract(unittest.TestCase):
    def test_legacy_module_aliases_registered(self):
        for mod_name in ("models_r3", "models_ab", "models_b0l", "algos_ddqn", "models"):
            self.assertIn(mod_name, sys.modules)
        self.assertTrue(hasattr(sys.modules["models_r3"], "B3Extractor"))
        self.assertTrue(hasattr(sys.modules["models_ab"], "B3Extractor"))
        self.assertTrue(hasattr(sys.modules["models_b0l"], "B0LongExtractor"))
        self.assertTrue(hasattr(sys.modules["algos_ddqn"], "DoubleDQN"))
        # Legacy models.B3Extractor preserves direct fuse.0.* sequential parameter path
        leg_b3 = sys.modules["models"].B3Extractor(gym.spaces.Box(-10.0, 10.0, shape=(332,), dtype=np.float32))
        self.assertIn("fuse.0.weight", dict(leg_b3.named_parameters()))

    def test_all_12_extractor_parameter_counts(self):
        expected_online_q = {
            ("DE", "B0", 40): 540_433,
            ("DE", "B0-L", 240): 591_633,
            ("DE", "FLAT-P", 332): 570_064,
            ("DE", "B3-Z", 332): 570_097,
            ("DE", "MM-P", 332): 570_092,
            ("DE", "B3", 332): 570_097,
            ("AB", "B0", 32): 538_385,
            ("AB", "B0-L", 192): 579_345,
            ("AB", "FLAT-P", 228): 568_030,
            ("AB", "B3-Z", 228): 567_921,
            ("AB", "MM-P", 228): 567_949,
            ("AB", "B3", 228): 567_921,
        }
        for (mkt, grp, obs_dim), exp_total in expected_online_q.items():
            space = gym.spaces.Box(low=-10.0, high=10.0, shape=(obs_dim,), dtype=np.float32)
            ext_cls = get_extractor(mkt, grp)
            ext = ext_cls(space)
            n_ext = sum(p.numel() for p in ext.parameters())
            arch = [ext.features_dim] + list(C.HEAD_ARCH) + [17]
            n_head = sum(a * b + b for a, b in zip(arch[:-1], arch[1:]))
            self.assertEqual(n_ext + n_head, exp_total, f"{mkt}-{grp} parameter mismatch")
            x = torch.zeros((2, obs_dim), dtype=torch.float32)
            with torch.no_grad():
                y = ext(x)
            self.assertTrue(bool(torch.isfinite(y).all()))

    def test_manuscript_encoder_aliases_resolve_to_canonical_groups(self):
        alias_map = {
            "CDTF": "B3",
            "FS4": "B0",
            "FS24": "B0-L",
            "CDTF-Z": "B3-Z",
            "FLAT-P": "FLAT-P",
            "MM-P": "MM-P",
        }
        for market in ("DE", "AB"):
            for alias, canonical in alias_map.items():
                variants = (alias, alias.lower(), f"{market}-{alias}", f"{market.lower()}-{alias.lower()}")
                for variant in variants:
                    self.assertEqual(C.normalize_group(market, variant), f"{market}-{canonical}")
                    self.assertIs(get_extractor(market, variant), get_extractor(market, canonical))

    def test_bundled_frozen_scalers_anti_leakage(self):
        scaler_files = sorted((REPO_ROOT / "manifests" / "frozen_scalers").glob("*_scaler.json"))
        self.assertEqual(len(scaler_files), 9)
        for sp in scaler_files:
            sc = load_scaler(sp)
            self.assertEqual(sc["fit_start"], 0)
            self.assertEqual(sc["fit_end"], C.TRAIN_END)
            self.assertEqual(len(scaler_sha256(sc)), 64)

        # Reject any scaler fitted beyond H_train = [0, 5088)
        bad = dict(sc, fit_end=8760)
        tmp = REPO_ROOT / "outputs" / "_test_bad_scaler.json"
        tmp.parent.mkdir(parents=True, exist_ok=True)
        try:
            tmp.write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_scaler(tmp)
        finally:
            if tmp.exists():
                tmp.unlink()

    def test_bundled_synthetic_demand_sha256(self):
        ds_mani = json.loads((REPO_ROOT / "manifests" / "dataset_manifest.json").read_text(encoding="utf-8"))
        bundled = [f for f in ds_mani["files"] if f["bundled_in_repo"]]
        self.assertEqual(len(bundled), 5)
        for item in bundled:
            p = REPO_ROOT / item["repo_relpath"]
            self.assertTrue(p.is_file(), f"Missing bundled demand file: {p}")
            self.assertEqual(file_sha256(p), item["sha256"])

    def test_manifests_and_reference_tables_integrity(self):
        runs_m = json.loads((REPO_ROOT / "manifests" / "runs_manifest_368.json").read_text(encoding="utf-8"))
        self.assertEqual(runs_m["total_runs"], 368)
        self.assertEqual(runs_m["rl_runs"], 350)
        self.assertEqual(runs_m["baseline_runs"], 18)
        self.assertEqual(runs_m["total_checkpoint_zips"], 700)

        with (REPO_ROOT / "manifests" / "evaluations_manifest_368.csv").open("r", encoding="utf-8") as f:
            n_evals = sum(1 for _ in csv.DictReader(f))
        self.assertEqual(n_evals, 4632)
        self.assertEqual(n_evals, runs_m["total_evaluation_rows"])

        prereg = pd.read_csv(REPO_ROOT / "reference" / "tables_368" / "preregistered_comparisons.csv")
        self.assertEqual(len(prereg), 84)

        tab6 = pd.read_csv(REPO_ROOT / "reference" / "analysis_368" / "A_three_family_B3_vs_B0_selected_and_ckpt50.csv")
        self.assertEqual(len(tab6), 36)

        with (REPO_ROOT / "manifests" / "ablation_rtx4090_checkpoints.csv").open("r", encoding="utf-8") as f:
            n_rtx = sum(1 for _ in csv.DictReader(f))
        self.assertEqual(n_rtx, 250)

        rel_m = json.loads((REPO_ROOT / "manifests" / "release_bundles_manifest.json").read_text(encoding="utf-8"))
        sums_lines = [ln.strip() for ln in (REPO_ROOT / "manifests" / "RELEASE_SHA256SUMS.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertEqual(len(rel_m["bundles"]), 10)
        self.assertEqual(len(sums_lines), 10)
        for b, ln in zip(rel_m["bundles"], sums_lines):
            self.assertEqual(ln, f"{b['sha256']}  {b['filename']}")

    def test_dp_solver_and_physics_parity(self):
        prices = np.linspace(20.0, 220.0, 48)
        res = solve_dp("AB", prices, grid_size=601, n_actions=17, initial_soc=0.5)
        self.assertAlmostEqual(res["dp_value"], res["trajectory_raw"], delta=5.0)
        soc = 0.5
        total = 0.0
        for t, a in enumerate(res["actions"]):
            after, _, _, _, r = transition("AB", soc, np.array([a]), prices[t])
            soc = float(after[0])
            total += float(r[0])
        self.assertAlmostEqual(total, res["trajectory_raw"], places=8)

    def test_no_personal_machine_paths_or_ppo_traces_in_tracked_files(self):
        forbidden_tokens = ("Users\\34972", "Users/34972", "liangyuanqi", "wuyou", "219.224.3.78", "153.0.134.134", "Desktop\\papers", "D:\\论文")
        ppo_regex = re.compile(r"\bppo\b|ppo@|wave3b|selected_438k|selected_876k|460-run|tables_460|analysis_460|runs_manifest_460|evaluations_manifest_460|AUDIT_REPORT_460|audit_summary_460", re.IGNORECASE)
        scan_roots = [
            REPO_ROOT / "src",
            REPO_ROOT / "scripts",
            REPO_ROOT / "docs",
            REPO_ROOT / "environment",
            REPO_ROOT / "manifests",
            REPO_ROOT / "reference",
            REPO_ROOT / "reports",
            REPO_ROOT / "data" / "README.md",
            REPO_ROOT / "README.md",
            REPO_ROOT / "train.py",
            REPO_ROOT / "evaluate_frozen.py",
            REPO_ROOT / "run_baselines.py",
            REPO_ROOT / "reproduce.py",
        ]
        for item in scan_roots:
            files = [item] if item.is_file() else [
                p for p in item.rglob("*")
                if p.is_file()
                and "__pycache__" not in p.parts
                and p.suffix.lower() not in {".png", ".jpg", ".jpeg", ".pdf"}
            ]
            for fp in files:
                txt = fp.read_text(encoding="utf-8", errors="ignore")
                for tok in forbidden_tokens:
                    self.assertNotIn(tok, txt, f"Forbidden personal path token '{tok}' found in {fp}")
                m = ppo_regex.search(txt)
                self.assertIsNone(m, f"Forbidden stale PPO/460 token '{m.group(0) if m else ''}' found in {fp}")

    def test_verify_never_passes_when_missing_or_corrupted_or_size_only(self):
        import reproduce

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            empty_data = td_path / "empty_data"
            empty_art = td_path / "empty_art"
            out = td_path / "out"
            empty_data.mkdir()
            empty_art.mkdir()

            # 1. Missing datasets & artifacts MUST fail (exit 1, status FAIL)
            args = SimpleNamespace(
                data_root=empty_data, artifacts_root=empty_art, output_dir=out,
                waves=None, run_ids=None, check_checkpoint_sha256=False, fast_size_only=False,
            )
            with redirect_stdout(io.StringIO()):
                rc = reproduce.cmd_verify(args)
            rep = json.loads((out / "verify_report.json").read_text(encoding="utf-8"))
            self.assertNotEqual(rc, 0)
            self.assertEqual(rep["status"], "FAIL")
            self.assertFalse(rep["full_368_suite_verified"])
            self.assertEqual(rep["sha256_mode"], "full_sha256")
            self.assertEqual(rep["production_368_artifacts"]["runs_missing_count"], 368)
            self.assertEqual(rep["production_368_artifacts"]["checkpoints_missing_count"], 700)

            # 2. Default verify parser enables full SHA256 (fast_size_only=False)
            parsed = reproduce.build_parser().parse_args(["verify"])
            self.assertFalse(parsed.fast_size_only)

            # 3. Scoped subset with missing checkpoint MUST fail even if run_meta exists
            runs_m = json.loads((REPO_ROOT / "manifests" / "runs_manifest_368.json").read_text(encoding="utf-8"))
            sample_rl = next(r for r in runs_m["runs"] if r["kind"] != "baseline")
            rdir = empty_art / sample_rl["rel_run_dir"]
            rdir.mkdir(parents=True, exist_ok=True)
            (rdir / "run_meta.json").write_text("{}", encoding="utf-8")
            args_sub = SimpleNamespace(
                data_root=empty_data, artifacts_root=empty_art, output_dir=out / "sub",
                waves=None, run_ids=[sample_rl["run_id"]], check_checkpoint_sha256=False, fast_size_only=False,
            )
            with redirect_stdout(io.StringIO()):
                rc_sub = reproduce.cmd_verify(args_sub)
            rep_sub = json.loads((out / "sub" / "verify_report.json").read_text(encoding="utf-8"))
            self.assertNotEqual(rc_sub, 0)
            self.assertEqual(rep_sub["status"], "FAIL")
            self.assertFalse(rep_sub["full_368_suite_verified"])
            self.assertGreater(rep_sub["production_368_artifacts"]["checkpoints_missing_count"], 0)
            self.assertGreater(rep_sub["production_368_artifacts"]["run_scalers_missing_count"], 0)

    def test_resume_cache_fingerprint_invalidates_on_any_change(self):
        import reproduce

        runs_m = json.loads((REPO_ROOT / "manifests" / "runs_manifest_368.json").read_text(encoding="utf-8"))
        sample_rl = next(r for r in runs_m["runs"] if r["run_id"] == "wave1_AB_dqn_B3_src2022_seed101")
        expected_lookup = reproduce._load_expected_eval_lookup()
        code_fp = reproduce._compute_code_fingerprint()
        runtime_fp = reproduce._runtime_fingerprint()

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            data_root = td_path / "data"
            art_root = td_path / "artifacts"
            rdir = art_root / sample_rl["rel_run_dir"]
            rdir.mkdir(parents=True, exist_ok=True)
            (rdir / "run_meta.json").write_text(json.dumps({"targets": [2022]}), encoding="utf-8")
            (rdir / "scaler.json").write_text(json.dumps({"fit_start": 0, "fit_end": 5088}), encoding="utf-8")
            (rdir / "selected.zip").write_bytes(b"fake-selected-v1")
            (rdir / "ckpt50.zip").write_bytes(b"fake-ckpt50-v1")
            ab_csv = data_root / "AB" / "2022" / "alberta_2022_electricity_final.csv"
            ab_csv.parent.mkdir(parents=True, exist_ok=True)
            ab_csv.write_text("col\n1\n", encoding="utf-8")

            def make_fp(device="cpu", override_code_fp=None):
                return reproduce._compute_run_cache_fingerprint(
                    run_entry=sample_rl, data_root=data_root, artifacts_root=art_root,
                    device=device, req_ckpts=[], expected_lookup=expected_lookup,
                    code_fp=override_code_fp or code_fp, runtime_fp=runtime_fp, file_hash_cache={},
                )

            fp0 = make_fp()
            cached = dict(
                run_id=sample_rl["run_id"], status="OK",
                episodes=[{"ckpt": "selected"}, {"ckpt": "ckpt50"}],
                cache_fingerprint=fp0, cache_fingerprint_sha256=fp0["fingerprint_sha256"],
            )
            needed = {"selected", "ckpt50"}
            # Exact match -> reusable
            self.assertEqual(reproduce._cache_invalidation_reason(cached, fp0, needed), "")
            # Missing fingerprint (legacy cache) -> invalidated
            legacy = {k: v for k, v in cached.items() if not k.startswith("cache_fingerprint")}
            self.assertEqual(reproduce._cache_invalidation_reason(legacy, fp0, needed), "missing_cache_fingerprint")
            # Code change -> invalidated
            fp_code = make_fp(override_code_fp={"code_sha256": "0" * 64})
            self.assertEqual(reproduce._cache_invalidation_reason(cached, fp_code, needed), "code_changed")
            # Config change (device) -> invalidated
            fp_cfg = make_fp(device="cuda")
            self.assertEqual(reproduce._cache_invalidation_reason(cached, fp_cfg, needed), "config_changed")
            # Input data change -> invalidated
            ab_csv.write_text("col\n2\n", encoding="utf-8")
            self.assertEqual(reproduce._cache_invalidation_reason(cached, make_fp(), needed), "input_data_changed")
            ab_csv.write_text("col\n1\n", encoding="utf-8")
            # Scaler change -> invalidated
            (rdir / "scaler.json").write_text(json.dumps({"fit_start": 0, "fit_end": 5088, "v": 2}), encoding="utf-8")
            self.assertEqual(reproduce._cache_invalidation_reason(cached, make_fp(), needed), "scaler_changed")
            (rdir / "scaler.json").write_text(json.dumps({"fit_start": 0, "fit_end": 5088}), encoding="utf-8")
            # Checkpoint change -> invalidated
            (rdir / "selected.zip").write_bytes(b"fake-selected-v2-tampered")
            self.assertEqual(reproduce._cache_invalidation_reason(cached, make_fp(), needed), "checkpoint_changed")

    def test_data_builders_never_claim_libm_ulp_without_reference_comparison(self):
        for rel in ("scripts/data/build_ab_dataset.py", "scripts/data/build_de_dataset.py"):
            src_txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
            self.assertNotIn("PLATFORM_LIBM_1ULP", src_txt)
            self.assertNotIn("<=1e-16 libm ULP", src_txt)
            self.assertIn("SHA256 MISMATCH", src_txt)
            self.assertIn("compare_against_reference_csv", src_txt)

    def test_published_audit_and_stack_docs_are_consistent(self):
        stack = json.loads((REPO_ROOT / "environment" / "server-training-stack.json").read_text(encoding="utf-8"))
        audit = json.loads((REPO_ROOT / "reports" / "audit_summary_368.json").read_text(encoding="utf-8"))
        local_env = stack["local_frozen_verification_environment"]
        self.assertNotIn("cross_platform_frozen_eval_max_diff_cad", local_env)
        tb_stack = local_env["track_b_frozen_eval_audit"]
        tb_audit = audit["status_separation"]["track_b_strict_numeric_match_1e6_cad"]
        self.assertEqual(tb_stack["strict_numeric_match_status"], "MISMATCH_UNDER_STRICT_1E6")
        self.assertEqual(tb_stack["strict_numeric_match_status"], tb_audit["status"])
        self.assertEqual(tb_stack["runs_ok_le_1e6_cad"], tb_audit["runs_ok_le_1e6_cad"])
        self.assertEqual(tb_stack["runs_mismatch_gt_1e6_cad"], tb_audit["runs_mismatch_gt_1e6_cad"])
        self.assertEqual(len(tb_audit["mismatch_run_ids_gt_1e6_cad"]), 114)


if __name__ == "__main__":
    unittest.main()
