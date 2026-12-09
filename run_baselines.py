"""Run non-RL Wave 0 benchmarks: backward Bellman DP Oracle, receding-horizon MPC, price-quantile rules, and Idle."""
import argparse
import json
from pathlib import Path

from evaluate_frozen import ledger_summary, write_ledger
from src import config_protocol as C
from src.baselines.mpc_persistence import run_mpc
from src.baselines.oracle_dp import run_oracle
from src.baselines.quantile_rules import run_reference
from src.datasets import fit_scaler, make_features

STRATEGY_ALIASES = {
    "oracle_disc17": "oracle_disc17",
    "oracle_cont": "oracle_cont",
    "oracle_cont101": "oracle_cont",
    "mpc_trail7d": "mpc_trail7d",
    "mpc_notv": "mpc_notv",
    "mpc_persist24h": "mpc_notv",
    "q25q75": "q25q75",
    "idle": "idle",
}


def run_single_baseline(market: str, year: int, window: str, strategy: str, source_year=None, data_root=None, features=None) -> dict:
    market = str(market).upper()
    year = int(year)
    canon = STRATEGY_ALIASES[strategy]
    start = C.VAL_END if window == "q4" else 0
    end = C.hours_in_year(year)
    if features is None:
        features = make_features(market, year, fit_scaler(market, year, data_root), data_root)

    if canon in ("oracle_disc17", "oracle_cont"):
        n_act = 17 if canon == "oracle_disc17" else 101
        res = run_oracle(market, year, start, end, n_actions=n_act, data_root=data_root, features=features)
    elif canon in ("mpc_trail7d", "mpc_notv"):
        res = run_mpc(market, year, start, end, trail7d_tv=(canon == "mpc_trail7d"), data_root=data_root, features=features)
    elif canon == "q25q75":
        src = int(source_year) if source_year is not None else year
        res = run_reference(market, year, start, end, source_year=src, data_root=data_root, features=features)
    else:
        res = run_reference(market, year, start, end, source_year=None, data_root=data_root, features=features)

    summary = ledger_summary(res["ledger"], market)
    summary.update(
        market=market,
        year=year,
        target_year=year,
        source_year=(int(source_year) if source_year is not None else year),
        window_type=window,
        strategy=canon,
        algo=canon,
        infer_ms_per_step=res.get("infer_ms_per_step", summary["infer_ms_per_step"]),
    )
    if "dp_value" in res:
        summary["dp_value"] = res["dp_value"]
        summary["replay_diff_cad"] = abs(float(res["dp_value"]) - float(res["score"]))
        summary["replay_diff_pct"] = res["replay_diff_pct"]
    return {"summary": summary, "ledger": res["ledger"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--market", choices=["DE", "AB"], required=True)
    parser.add_argument("--year", type=int, required=True, help="Target evaluation year")
    parser.add_argument("--window", choices=["full", "q4"], default="full")
    parser.add_argument("--strategy", choices=sorted(STRATEGY_ALIASES.keys()), required=True)
    parser.add_argument("--source-year", type=int, help="Source anchor year for frozen q25q75 thresholds")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, help="Dataset root directory (default: ./data or $BESS_DATA_ROOT)")
    args = parser.parse_args()

    out = run_single_baseline(
        args.market, args.year, args.window, args.strategy,
        source_year=args.source_year, data_root=args.data_root,
    )
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_ledger(out_dir / "ledger.csv.gz", out["ledger"])
    summary = out["summary"]
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"{summary['market']} {summary['year']} ({summary['window_type']}) [{summary['strategy']}]: "
        f"net_return={summary['score']:.2f} (cash={summary['cash']:.2f}, degr={summary['degr_cost']:.2f}, EFC={summary['efc']:.1f})"
    )


if __name__ == "__main__":
    main()
