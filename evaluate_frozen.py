"""Zero-retraining deterministic frozen cross-year evaluation and hourly ledger exporter."""
import argparse
import csv
import gzip
import json
import time
from pathlib import Path

import numpy as np
from stable_baselines3 import DQN, PPO, SAC

from src import config_protocol as C
from src.datasets import load_scaler, make_features
from src.environments.env_unified import make_env
from src.models.algos_ddqn import DoubleDQN

ALGORITHMS = {"dqn": DQN, "ft": DQN, "ddqn": DoubleDQN, "ppo": PPO, "sac": SAC}


def write_ledger(path, rows) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError("Cannot write an empty dispatch ledger")
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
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
    checkpoint_tags=None, save_ledgers: bool = True,
) -> list:
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "run_meta.json").read_text(encoding="utf-8"))
    scaler = load_scaler(run_dir / "scaler.json")
    source = int(meta["source_year"])
    market = meta["market"]
    targets = list(targets if targets is not None else C.YEARS[market])
    tags = checkpoint_tags or meta.get("checkpoint_tags", ["selected", "ckpt50"])
    records = []

    for tag in tags:
        model = ALGORITHMS[meta["algo"]].load(str(run_dir / f"{tag}.zip"), device=device)
        for year in targets:
            year = int(year)
            feats = make_features(market, year, scaler, data_root=data_root)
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
                write_ledger(run_dir / rel_ledger, rows)
            base = dict(
                market=market, source_year=source, target_year=year,
                start=start, end=end, window_type=win, ckpt=tag,
                ledger_path=rel_ledger, slice_of_full=False,
            )
            records.append(dict(base, **summary))
            if not start:
                q4_rows = [r for r in rows if int(r["idx"]) >= C.VAL_END]
                sliced = dict(base, start=C.VAL_END, window_type="q4", slice_of_full=True)
                records.append(dict(sliced, **ledger_summary(q4_rows, market)))
        del model

    if save_ledgers:
        (run_dir / "evaluations.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="Trained run directory containing selected.zip & scaler.json")
    parser.add_argument("--targets", type=int, nargs="*", help="Target evaluation years (default: all years in market)")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--data-root", type=Path, help="Dataset root directory (default: ./data or $BESS_DATA_ROOT)")
    args = parser.parse_args()
    records = evaluate_run(args.run_dir, targets=args.targets, device=args.device, data_root=args.data_root)
    for rec in records:
        if rec["ckpt"] == "selected" and not rec["slice_of_full"]:
            print(
                f"{rec['market']} src={rec['source_year']} -> tgt={rec['target_year']} ({rec['window_type']}): "
                f"net_return={rec['score']:.2f} (cash={rec['cash']:.2f}, degr={rec['degr_cost']:.2f}, EFC={rec['efc']:.1f})"
            )


if __name__ == "__main__":
    main()
