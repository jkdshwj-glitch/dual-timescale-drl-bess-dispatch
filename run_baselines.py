"""Run non-RL benchmarks: backward Bellman DP Oracle, receding-horizon MPC, price-quantile rules, and Idle."""
import argparse
import json
from pathlib import Path

from evaluate_frozen import ledger_summary, write_ledger
from src import config_protocol as C
from src.baselines.mpc_persistence import run_mpc
from src.baselines.oracle_dp import run_oracle
from src.baselines.quantile_rules import run_reference
from src.datasets import fit_scaler, make_features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--market", choices=["DE", "AB"], required=True)
    parser.add_argument("--year", type=int, required=True, help="Target evaluation year")
    parser.add_argument("--window", choices=["full", "q4"], default="full")
    parser.add_argument(
        "--strategy",
        choices=["oracle_disc17", "oracle_cont101", "mpc_trail7d", "mpc_persist24h", "q25q75", "idle"],
        required=True,
    )
    parser.add_argument("--source-year", type=int, help="Source anchor year for frozen q25q75 thresholds")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, help="Dataset root directory (default: ./data or $BESS_DATA_ROOT)")
    args = parser.parse_args()

    start = C.VAL_END if args.window == "q4" else 0
    end = C.hours_in_year(args.year)
    features = make_features(args.market, args.year, fit_scaler(args.market, args.year, args.data_root), args.data_root)

    if args.strategy in ("oracle_disc17", "oracle_cont101"):
        n_act = 17 if args.strategy == "oracle_disc17" else 101
        res = run_oracle(args.market, args.year, start, end, n_actions=n_act, data_root=args.data_root, features=features)
    elif args.strategy in ("mpc_trail7d", "mpc_persist24h"):
        res = run_mpc(
            args.market, args.year, start, end,
            trail7d_tv=(args.strategy == "mpc_trail7d"),
            data_root=args.data_root, features=features,
        )
    elif args.strategy == "q25q75":
        src = args.source_year if args.source_year is not None else args.year
        res = run_reference(args.market, args.year, start, end, source_year=src, data_root=args.data_root, features=features)
    else:
        res = run_reference(args.market, args.year, start, end, source_year=None, data_root=args.data_root, features=features)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_ledger(out_dir / "ledger.csv.gz", res["ledger"])
    summary = ledger_summary(res["ledger"], args.market)
    summary.update(
        market=args.market,
        target_year=args.year,
        window=args.window,
        strategy=args.strategy,
        infer_ms_per_step=res.get("infer_ms_per_step", summary["infer_ms_per_step"]),
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"{args.market} {args.year} ({args.window}) [{args.strategy}]: "
        f"net_return={summary['score']:.2f} (cash={summary['cash']:.2f}, degr={summary['degr_cost']:.2f}, EFC={summary['efc']:.1f})"
    )


if __name__ == "__main__":
    main()
