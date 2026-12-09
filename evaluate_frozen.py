"""Zero-retraining deterministic frozen cross-year evaluation and hourly ledger exporter."""
import argparse
import csv
import gzip
import json
import os
import time
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import torch
from stable_baselines3 import DQN, PPO, SAC

torch.set_num_threads(1)
warnings.filterwarnings("ignore", message="Could not deserialize object .*")
warnings.filterwarnings("ignore", message="You are using `torch.load` with `weights_only=False`.*")
warnings.filterwarnings("ignore", message="As shared layers in the mlp_extractor are deprecated.*")

import src.compat  # noqa: F401 - register legacy checkpoint module aliases
from src import config_protocol as C
from src.datasets import file_sha256, load_scaler, make_features, scaler_sha256
from src.environments.env_unified import make_env
from src.models.algos_ddqn import DoubleDQN

ALGORITHMS = {"dqn": DQN, "ft": DQN, "ddqn": DoubleDQN, "ppo": PPO, "sac": SAC}


def write_ledger(path, rows) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError("Cannot write an empty dispatch ledger")
    opener = gzip.open if path.suffix == ".gz" else open
    temp = path.with_name(path.name + ".tmp")
    with opener(temp, "wt", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)
    return path


def ledger_summary(rows: list, market: str, infer_sec: float = 0.0) -> dict:
    if not rows:
        raise ValueError("Empty evaluation window")
    cash = sum(float(x["cash"]) for x in rows)
    degradation = sum(float(x["degr_cost"]) for x in rows)
    throughput = sum(abs(float(x["soc_after"]) - float(x["soc_before"])) for x in rows)
    return dict(
        score=float(cash - degradation),
        cash=float(cash),
        degr_cost=float(degradation),
        efc=float(throughput / 2.0),
        idle_hours=int(sum(abs(float(x["flow"])) < 1e-12 for x in rows)),
        n_hours=len(rows),
        infer_ms_per_step=1000.0 * infer_sec / len(rows),
        soc_initial=float(rows[0]["soc_before"]),
        soc_final=float(rows[-1]["soc_after"]),
    )


def score_episode(
    model, market: str, year: int, group: str, scaler: dict,
    start: int, end: int, continuous_action: bool = False,
    data_root=None, features=None,
):
    if scaler.get("fit_start") != 0 or scaler.get("fit_end") != C.TRAIN_END:
        raise ValueError("Scaler fit bounds violate frozen H_train = [0, 5088) protocol")
    env = make_env(
        market, year, group=group, scaler=scaler, training=False,
        start=start, end=end, continuous_action=continuous_action,
        data_root=data_root, features=features,
    )
    obs = env.reset()
    infer_sec = 0.0
    reward_sum = 0.0
    done = False
    while not done:
        t0 = time.perf_counter()
        action, _ = model.predict(obs, deterministic=True)
        infer_sec += time.perf_counter() - t0
        obs, reward, done, _ = env.step(action)
        if not np.isfinite(reward) or not np.isfinite(obs).all():
            raise FloatingPointError("Non-finite reward or observation during frozen evaluation")
        reward_sum += float(reward)
    rows = list(env.ledger)
    summary = ledger_summary(rows, market, infer_sec)
    if abs(summary["score"] - reward_sum) > max(1e-6, abs(reward_sum) * 1e-12):
        raise RuntimeError("Unshaped evaluation reward diverges from cash minus degradation")
    env.close()
    return summary, rows


def evaluate_run(
    run_dir, targets=None, device: str = "cpu", data_root=None,
    checkpoint_tags=None, save_ledgers: bool = False, output_dir=None,
    scaler_path=None, precomputed_features: dict = None,
) -> list:
    """Evaluate frozen checkpoints strictly using the source-year frozen scaler.

    By default (`save_ledgers=False`), `run_dir` is treated as strictly read-only.
    When `output_dir` is supplied with `save_ledgers=True`, ledgers and `evaluations.json`
    are written into `output_dir` without modifying `run_dir`.
    """
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "run_meta.json").read_text(encoding="utf-8"))
    s_path = Path(scaler_path) if scaler_path is not None else (run_dir / "scaler.json")
    scaler = load_scaler(s_path)
    scaler_file_hash = file_sha256(s_path)
    scaler_struct_hash = scaler_sha256(scaler)
    source = int(meta["source_year"])
    market = str(meta["market"]).upper()
    if targets is None:
        targets = list(meta.get("targets") or C.YEARS[market])
    else:
        targets = list(targets)
    tags = list(checkpoint_tags or meta.get("checkpoint_tags", ["selected", "ckpt50"]))
    out_root = Path(output_dir) if output_dir is not None else run_dir
    records = []

    feature_cache = {}
    for year in targets:
        y = int(year)
        if precomputed_features is not None and y in precomputed_features:
            feature_cache[y] = precomputed_features[y]
        else:
            feature_cache[y] = make_features(market, y, scaler, data_root=data_root)

    for tag in tags:
        ckpt_file = run_dir / f"{tag}.zip"
        if not ckpt_file.is_file():
            raise FileNotFoundError(f"Missing frozen checkpoint: {ckpt_file}")
        ckpt_hash = file_sha256(ckpt_file)
        model = ALGORITHMS[meta["algo"]].load(str(ckpt_file), device=device)
        for year in targets:
            year = int(year)
            feats = feature_cache[year]
            end = len(feats.df)
            start = C.VAL_END if year == source else 0
            summary, rows = score_episode(
                model, market, year, meta["group"], scaler,
                start, end, continuous_action=(meta["algo"] == "sac"),
                data_root=data_root, features=feats,
            )
            win = "q4" if start else "full"
            rel_ledger = f"ledgers/{tag}_{year}_{win}.csv.gz"
            if save_ledgers:
                write_ledger(out_root / rel_ledger, rows)
            base = dict(
                market=market,
                source_year=source,
                target_year=year,
                year=year,
                start=start,
                end=end,
                ledger_start=start,
                ledger_end=end,
                window_type=win,
                ckpt=tag,
                ledger_path=rel_ledger,
                checkpoint_sha256=ckpt_hash,
                scaler_file_sha256=scaler_file_hash,
                slice_of_full=False,
            )
            records.append(dict(base, **summary))
            if not start:
                q4_rows = [r for r in rows if int(r["idx"]) >= C.VAL_END]
                sliced = dict(base, start=C.VAL_END, window_type="q4", slice_of_full=True)
                records.append(dict(sliced, **ledger_summary(q4_rows, market)))
        del model

    if file_sha256(s_path) != scaler_file_hash or scaler_sha256(scaler) != scaler_struct_hash:
        raise RuntimeError("Frozen source-year scaler was mutated during cross-year evaluation")

    if save_ledgers:
        out_root.mkdir(parents=True, exist_ok=True)
        (out_root / "evaluations.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="Frozen run directory containing selected.zip & scaler.json (read-only)")
    parser.add_argument("--targets", type=int, nargs="*", help="Target evaluation years (default: run_meta targets or all market years)")
    parser.add_argument("--checkpoints", nargs="*", help="Checkpoint tags to evaluate (default: all tags in run_meta.json)")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--data-root", type=Path, help="Dataset root directory (default: ./data or $BESS_DATA_ROOT)")
    parser.add_argument("--output-dir", type=Path, help="Optional directory outside --run-dir to export ledgers & evaluations.json")
    parser.add_argument("--compare-existing", action="store_true", help="Verify replayed scores against run_dir/evaluations.json (tol=1e-6 CAD)")
    args = parser.parse_args()

    if args.output_dir is not None:
        if args.output_dir.resolve() == args.run_dir.resolve() or args.run_dir.resolve() in args.output_dir.resolve().parents:
            raise ValueError("--output-dir must be outside the immutable --run-dir")

    records = evaluate_run(
        args.run_dir,
        targets=args.targets,
        device=args.device,
        data_root=args.data_root,
        checkpoint_tags=args.checkpoints,
        save_ledgers=(args.output_dir is not None),
        output_dir=args.output_dir,
    )
    for rec in records:
        if not rec["slice_of_full"]:
            print(
                f"[{rec['ckpt']}] {rec['market']} src={rec['source_year']} -> tgt={rec['target_year']} "
                f"({rec['window_type']}): net_return={rec['score']:.2f} "
                f"(cash={rec['cash']:.2f}, degr={rec['degr_cost']:.2f}, EFC={rec['efc']:.1f})"
            )

    if args.compare_existing:
        ref_path = args.run_dir / "evaluations.json"
        expected = json.loads(ref_path.read_text(encoding="utf-8"))
        want = {(r["ckpt"], int(r["target_year"]), r["window_type"]): r for r in expected}
        max_diff = 0.0
        for rec in records:
            key = (rec["ckpt"], int(rec["target_year"]), rec["window_type"])
            if key not in want:
                raise KeyError(f"Reference key missing in {ref_path}: {key}")
            diff = abs(float(rec["score"]) - float(want[key]["score"]))
            max_diff = max(max_diff, diff)
            if diff > 1e-6:
                raise RuntimeError(f"Replay score mismatch for {key}: got {rec['score']} vs ref {want[key]['score']} (diff={diff})")
        print(f"Replay verification PASS ({len(records)} windows checked, max |diff| = {max_diff:.3e} CAD <= 1e-6 CAD).")


if __name__ == "__main__":
    main()
