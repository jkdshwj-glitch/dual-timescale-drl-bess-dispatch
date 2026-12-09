"""Download German DE-LU day-ahead hourly electricity prices from Bundesnetzagentur / SMARD (CC BY 4.0).

Chart ID 4169 (Marktdaten: Day-Ahead Auktion DE-LU, hourly resolution, UTC timestamps).
Applies the benchmark-inherited fixed 1.45 CAD/EUR conversion factor ONCE to produce `price_cad_mwh`.

Usage:
    python scripts/data/fetch_smard_de.py --years 2021 2023 2024 2025 --out-dir data/raw/DE
"""
import argparse
import json
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

INDEX_URL = "https://www.smard.de/app/chart_data/4169/DE/index_hour.json"
CHUNK_URL = "https://www.smard.de/app/chart_data/4169/DE/4169_DE_hour_{ts}.json"
EUR_TO_CAD = 1.45


def expected_hours(year: int) -> int:
    return 8784 if (year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)) else 8760


def fetch_json(url: str, timeout: int = 30) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "bess-drl-repro/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def fetch_year(year: int, out_dir: Path) -> Path:
    out_dir = Path(out_dir) / str(year)
    out_dir.mkdir(parents=True, exist_ok=True)
    index = fetch_json(INDEX_URL)
    ts_all = index["timestamps"]
    lo = int(datetime(year, 1, 1, tzinfo=timezone.utc).timestamp() * 1000) - 7 * 86400 * 1000
    hi = int(datetime(year + 1, 1, 8, tzinfo=timezone.utc).timestamp() * 1000)
    chunks = [t for t in ts_all if lo <= t <= hi]
    if not chunks:
        raise RuntimeError(f"No SMARD hourly chunks found for year {year}")

    series = {}
    for ts in chunks:
        obj = fetch_json(CHUNK_URL.format(ts=ts))
        for point in obj.get("series") or []:
            if point and len(point) >= 2 and point[1] is not None:
                series[int(point[0])] = float(point[1])

    rows = sorted(series.items())
    df = pd.DataFrame(rows, columns=["ts_ms", "price_eur_mwh"])
    df["Date"] = pd.to_datetime(df["ts_ms"], unit="ms", utc=True)
    df = df[
        (df["Date"] >= f"{year}-01-01 00:00:00+00:00")
        & (df["Date"] <= f"{year}-12-31 23:00:00+00:00")
    ].copy()
    df = df.sort_values("Date").drop_duplicates("Date")

    n_exp = expected_hours(year)
    full = pd.date_range(f"{year}-01-01 00:00:00+00:00", periods=n_exp, freq="h", tz="UTC")
    missing = full.difference(pd.DatetimeIndex(df["Date"]))
    if len(missing) != 0 or len(df) != n_exp:
        raise RuntimeError(f"SMARD {year}: expected {n_exp} contiguous UTC hours, got {len(df)} (missing={len(missing)})")

    # Fixed 1.45 EUR -> CAD conversion is applied ONCE here and NEVER repeated downstream.
    df["price_cad_mwh"] = df["price_eur_mwh"] * EUR_TO_CAD
    csv_path = out_dir / f"smard_{year}_price_hourly.csv"
    df[["Date", "price_eur_mwh", "price_cad_mwh"]].to_csv(csv_path, index=False, encoding="utf-8")

    meta = dict(
        source=INDEX_URL,
        chart_id=4169,
        region="DE-LU",
        license="CC BY 4.0 (Bundesnetzagentur / SMARD.de)",
        year=year,
        rows=int(len(df)),
        expected_hours=n_exp,
        missing_hours=0,
        first_utc=str(df["Date"].iloc[0]),
        last_utc=str(df["Date"].iloc[-1]),
        eur_to_cad_applied_once=EUR_TO_CAD,
        price_eur_mean=float(df["price_eur_mwh"].mean()),
        price_cad_mean=float(df["price_cad_mwh"].mean()),
        negative_hours=int((df["price_eur_mwh"] < 0).sum()),
        fetched_utc=datetime.now(timezone.utc).isoformat(),
    )
    (out_dir / f"smard_{year}_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[SMARD {year}] Saved {csv_path} ({len(df)} UTC hours, mean={meta['price_cad_mean']:.2f} CAD/MWh)")
    return csv_path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--years", type=int, nargs="+", default=[2021, 2023, 2024, 2025])
    ap.add_argument("--out-dir", type=Path, default=Path("data/raw/DE"))
    args = ap.parse_args()
    for yr in args.years:
        fetch_year(yr, args.out_dir)


if __name__ == "__main__":
    main()
