"""Assemble German (DE, 2021-2025) hourly processed CSVs and verify SHA256 fingerprints.

Inputs per year (2021, 2023, 2024, 2025; 2022 comes directly from upstream `masa2203/battery-dispatch-with-DRL`):
  - `smard_<year>_price_hourly.csv` (from `fetch_smard_de.py`, containing `price_cad_mwh` = 1.45 * EUR/MWh)
  - `ninja_pv_54.2000_8.9000_<year>.csv` (Renewables.ninja 1 kW PV + MERRA-2 temperature in degC)
  - `ninja_wind_54.2000_8.9000_<year>.csv` (Renewables.ninja 2300 kW Siemens SWT-2.3-101 wind in kW)

Anti-double-FX rule:
  - Requires `price_cad_mwh` (already converted once at 1.45 CAD/EUR) OR raw `price_eur_mwh` (which is multiplied
    once by 1.45). If a file already supplies `pool_price` in CAD/MWh, `--price-already-cad` must be explicitly
    acknowledged and NO 1.45 multiplication is performed.

Unit conventions preserved verbatim from Sage & Zhao (2025):
  - `pv_power`: numeric column from 1 kW PV ninja file (range 0..0.86), interpreted directly in MW for a 1 MW array.
  - `wind_power`: numeric column in kW (range 0..2295 kW), divided by 1000.0 inside `src/datasets.py` to obtain MW.
  - `demand` (in `ind_demand_shift_<year>.csv` / `demand_2025.csv`): synthetic single-shift load in kW (`seed=22`,
    `FACTOR=4500`), divided by 1000.0 inside `src/datasets.py` to obtain MW.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = REPO_ROOT / "manifests" / "dataset_manifest.json"
EUR_TO_CAD = 1.45

WORKDAY_PROFILE = [
    0.1, 0.1, 0.1, 0.1, 0.1, 0.15, 0.21, 0.36, 0.68, 0.74, 0.81, 0.89,
    0.74, 0.85, 0.93, 0.88, 0.8, 0.61, 0.31, 0.2, 0.14, 0.1, 0.1, 0.1,
]
WEEKEND_PROFILE = [0.1] * 24
DEMAND_FACTOR_KW = 4500

GERMAN_HOLIDAYS = {
    2021: ["2021-01-01", "2021-04-02", "2021-04-05", "2021-05-01", "2021-05-13",
           "2021-05-24", "2021-10-03", "2021-10-31", "2021-12-25", "2021-12-26", "2021-12-31"],
    2022: ["2022-01-01", "2022-04-15", "2022-04-18", "2022-05-01", "2022-05-26",
           "2022-06-06", "2022-10-03", "2022-10-31", "2022-12-25", "2022-12-26", "2022-12-31"],
    2023: ["2023-01-01", "2023-04-07", "2023-04-10", "2023-05-01", "2023-05-18",
           "2023-05-29", "2023-10-03", "2023-10-31", "2023-12-25", "2023-12-26", "2023-12-31"],
    2024: ["2024-01-01", "2024-03-29", "2024-04-01", "2024-05-01", "2024-05-09",
           "2024-05-20", "2024-10-03", "2024-10-31", "2024-12-25", "2024-12-26", "2024-12-31"],
    2025: ["2025-01-01", "2025-04-18", "2025-04-21", "2025-05-01", "2025-05-29",
           "2025-06-09", "2025-10-03", "2025-10-31", "2025-12-25", "2025-12-26", "2025-12-31"],
}


def expected_hours(year: int) -> int:
    return 8784 if int(year) == 2024 else 8760


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_ninja_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, skiprows=3, parse_dates=["time"])
    df["time"] = pd.to_datetime(df["time"], utc=True)
    return df


def generate_synthetic_demand_kw(local_dates, temperatures, year: int) -> np.ndarray:
    """Reproduce the exact single-shift industrial load generator (seed=22, FACTOR=4500).

    Note: Preserves the upstream `masa2203` weekly PRNG draw (`_ = np.random.normal(1, 0.1)`)
    which advances NumPy's Mersenne Twister state at each ISO week boundary without multiplying
    `weekly_perturb`, ensuring byte-identical reproduction of `ind_demand_shift_<year>.csv`.
    """
    holidays = set(GERMAN_HOLIDAYS[int(year)])
    np.random.seed(22)
    week = 0
    weekly_perturb = 1.0
    out = []
    for dt, temp in zip(local_dates, temperatures):
        if dt.weekday() in (5, 6) or str(dt.date()) in holidays:
            demand = WEEKEND_PROFILE[dt.hour]
        else:
            demand = WORKDAY_PROFILE[dt.hour]
        if temp > 25:
            demand += 0.01
            if temp > 30:
                demand += 0.025
        if temp < 10:
            demand += 0.01
            if temp < 0:
                demand += 0.025
                if temp < -10:
                    demand += 0.05
                    if temp < -20:
                        demand += 0.05
        demand *= np.random.normal(loc=1.0, scale=0.05)
        if week != dt.isocalendar().week:
            week = dt.isocalendar().week
            _ = np.random.normal(loc=1.0, scale=0.1)  # upstream RNG state advance preserved
        demand *= weekly_perturb
        demand *= DEMAND_FACTOR_KW
        out.append(demand)
    return np.asarray(out, dtype=np.float64)


def compute_berlin_time_features(local_series: pd.Series, year: int) -> pd.DataFrame:
    holidays = set(GERMAN_HOLIDAYS[int(year)])
    h = local_series.dt.hour
    week = local_series.dt.isocalendar().week.astype(int)
    month = local_series.dt.month
    workday = ((local_series.dt.weekday < 5) & (~local_series.dt.strftime("%Y-%m-%d").isin(holidays))).astype(int)
    return pd.DataFrame({
        "h": h,
        "cos_h": np.cos(2.0 * np.pi * h / 23.0),
        "sin_h": np.sin(2.0 * np.pi * h / 23.0),
        "week": week,
        "cos_w": np.cos(2.0 * np.pi * week / 52.0),
        "sin_w": np.sin(2.0 * np.pi * week / 52.0),
        "month": month,
        "cos_m": np.cos(2.0 * np.pi * month / 12.0),
        "sin_m": np.sin(2.0 * np.pi * month / 12.0),
        "workday": workday,
    })


def build_year(year: int, price_csv: Path, pv_csv: Path, wind_csv: Path, out_dir: Path, rebuild_demand: bool = False) -> Path:
    n_hours = expected_hours(year)
    price = pd.read_csv(price_csv, parse_dates=["Date"])
    price["Date"] = pd.to_datetime(price["Date"], utc=True)
    if "price_cad_mwh" in price.columns:
        price_cad = price["price_cad_mwh"].to_numpy(np.float64)
    elif "price_eur_mwh" in price.columns:
        price_cad = price["price_eur_mwh"].to_numpy(np.float64) * EUR_TO_CAD
    elif "pool_price" in price.columns:
        raise ValueError(
            f"{price_csv} already contains `pool_price` (assumed CAD/MWh). "
            "Refusing to multiply by 1.45 to prevent double FX conversion."
        )
    else:
        raise ValueError(f"Expected `price_cad_mwh` or `price_eur_mwh` in {price_csv}")
    price = price.copy()
    price["pool_price"] = price_cad

    pv = load_ninja_csv(pv_csv)
    wd = load_ninja_csv(wind_csv)

    df = price[["Date", "pool_price"]].merge(pv[["time", "electricity", "temperature"]], left_on="Date", right_on="time", how="inner")
    df = df.merge(wd[["time", "electricity", "wind_speed"]], on="time", how="inner", suffixes=("", "_wind"))
    df = df.rename(columns={"electricity": "pv_power", "electricity_wind": "wind_power"})
    if len(df) != n_hours:
        raise RuntimeError(f"DE {year}: expected {n_hours} merged UTC hours, got {len(df)}")

    df["Date_local"] = df["Date"].dt.tz_convert("Europe/Berlin")
    tf = compute_berlin_time_features(df["Date_local"], year)
    out = pd.concat([df[["Date", "Date_local", "pool_price", "pv_power", "temperature", "wind_power", "wind_speed"]], tf], axis=1)
    out = out.sort_values("Date").reset_index(drop=True)

    yr_out = Path(out_dir) / "DE" / str(year)
    yr_out.mkdir(parents=True, exist_ok=True)
    demand_name = "demand_2025.csv" if int(year) == 2025 else f"ind_demand_shift_{year}.csv"
    demand_path = yr_out / demand_name

    if rebuild_demand or not demand_path.is_file():
        d_kw = generate_synthetic_demand_kw(out["Date_local"].tolist(), out["temperature"].to_numpy(), year)
        pd.DataFrame({"demand": d_kw}).to_csv(demand_path, index=True, encoding="utf-8")

    demand_df = pd.read_csv(demand_path, index_col=0)
    if int(year) == 2025:
        out["demand"] = demand_df["demand"].to_numpy(np.float64) / 1000.0
        out["re_power"] = out["pv_power"].to_numpy(np.float64) + out["wind_power"].to_numpy(np.float64) / 1000.0

    if out.isna().any().any():
        raise RuntimeError(f"DE {year}: NaN detected in assembled table")

    main_path = yr_out / f"all_data_{year}.csv"
    out.to_csv(main_path, index=True, encoding="utf-8")
    print(f"[DE {year}] Built {main_path} ({len(out)} rows, {out.shape[1]} cols, sha256={sha256_file(main_path)[:16]})")
    return main_path


def compare_against_reference_csv(built_csv: Path, ref_csv: Path, expected_sha256: str) -> dict:
    """Explicitly compare a built DE CSV column-by-column against a SHA256-verified reference CSV."""
    ref_sha = sha256_file(ref_csv)
    if ref_sha != expected_sha256:
        raise RuntimeError(
            f"Reference CSV {ref_csv} SHA256 {ref_sha} does not match manifest {expected_sha256}"
        )
    df_new = pd.read_csv(built_csv, index_col=0)
    df_ref = pd.read_csv(ref_csv, index_col=0)
    if list(df_new.columns) != list(df_ref.columns) or len(df_new) != len(df_ref):
        return dict(verified_equivalent=False, reason="schema_or_length_mismatch")
    trig_cols = {"cos_h", "sin_h", "cos_w", "sin_w", "cos_m", "sin_m"}
    max_non_trig = 0.0
    max_trig = 0.0
    max_f32 = 0.0
    for col in df_ref.columns:
        if df_ref[col].dtype == object:
            if not (df_new[col].astype(str).to_numpy() == df_ref[col].astype(str).to_numpy()).all():
                return dict(verified_equivalent=False, reason=f"string_column_diff:{col}")
        else:
            a = df_new[col].to_numpy(np.float64)
            b = df_ref[col].to_numpy(np.float64)
            d = float(np.max(np.abs(a - b)))
            d32 = float(np.max(np.abs(a.astype(np.float32) - b.astype(np.float32))))
            max_f32 = max(max_f32, d32)
            if col in trig_cols:
                max_trig = max(max_trig, d)
            else:
                max_non_trig = max(max_non_trig, d)
    ok = (max_non_trig == 0.0 and max_f32 == 0.0 and max_trig <= 1e-15)
    return dict(
        verified_equivalent=ok,
        max_non_trig_diff=max_non_trig,
        max_trig_diff=max_trig,
        max_float32_diff=max_f32,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--year", type=int, choices=[2021, 2023, 2024, 2025], required=True)
    ap.add_argument("--raw-dir", type=Path, default=Path("data/raw/DE"))
    ap.add_argument("--out-dir", type=Path, default=Path("data"))
    ap.add_argument("--rebuild-demand", action="store_true")
    ap.add_argument(
        "--reference-data-root",
        type=Path,
        help="Optional directory holding SHA256-locked reference CSVs for explicit column-wise verification on hash mismatch",
    )
    args = ap.parse_args()

    yr_raw = Path(args.raw_dir) / str(args.year)
    price_csv = yr_raw / f"smard_{args.year}_price_hourly.csv"
    pv_candidates = sorted(yr_raw.glob(f"*pv*{args.year}*.csv"))
    wind_candidates = sorted(yr_raw.glob(f"*wind*{args.year}*.csv"))
    if not price_csv.is_file() or not pv_candidates or not wind_candidates:
        raise SystemExit(f"Missing raw inputs under {yr_raw} (need smard_{args.year}_price_hourly.csv, *pv*{args.year}*.csv, *wind*{args.year}*.csv)")

    main_path = build_year(args.year, price_csv, pv_candidates[0], wind_candidates[0], args.out_dir, args.rebuild_demand)
    if MANIFEST_PATH.is_file():
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        for item in manifest.get("files", []):
            if item["market"] == "DE" and item["year"] == args.year and item["filename"] == main_path.name:
                obs = sha256_file(main_path)
                if obs == item["sha256"]:
                    status = "SHA256 EXACT MATCH"
                elif args.reference_data_root is not None:
                    ref_csv = Path(args.reference_data_root) / "DE" / str(args.year) / main_path.name
                    if not ref_csv.is_file():
                        ref_csv = Path(args.reference_data_root) / "DE" / "\u5904\u7406\u540e\u6570\u636e" / str(args.year) / main_path.name
                    if not ref_csv.is_file():
                        status = (
                            f"SHA256 MISMATCH — UNVERIFIED (observed={obs} != expected={item['sha256']}; "
                            f"reference CSV not found under {args.reference_data_root})"
                        )
                    else:
                        cmp_info = compare_against_reference_csv(main_path, ref_csv, item["sha256"])
                        if cmp_info["verified_equivalent"]:
                            status = (
                                f"SHA256 DIFFERS — VERIFIED NUMERICALLY EQUIVALENT against reference CSV "
                                f"(non_trig_max_diff={cmp_info['max_non_trig_diff']:.1e}, "
                                f"trig_cos_sin_max_diff={cmp_info['max_trig_diff']:.2e}, "
                                f"float32_max_diff={cmp_info['max_float32_diff']:.1e})"
                            )
                        else:
                            raise RuntimeError(
                                f"DE {args.year}: SHA256 mismatch AND content differs from reference CSV: {cmp_info}"
                            )
                else:
                    status = (
                        f"SHA256 MISMATCH — UNVERIFIED (observed={obs} != expected={item['sha256']}; "
                        f"numeric equivalence NOT verified because --reference-data-root was not provided)"
                    )
                print(f"  Manifest SHA256 check: {status}")


if __name__ == "__main__":
    main()
