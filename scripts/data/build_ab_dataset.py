"""Download or process the official AESO bulk CSV into 2021-2024 Alberta hourly datasets (CAD/MWh).

Official public AESO bulk report (free, no API key required):
  https://www.aeso.ca/assets/Uploads/data-requests/Hourly_Metered_Volumes_and_Pool_Price_and_AIL_2020-Jul2025.csv
  Expected raw SHA256: 6fbd272eb2db3638e86b22fa7965474cbcb91a946257abef232529db0c5f62da

Conventions:
  - Uses ONLY `Date_Begin_GMT` (UTC hour-beginning) and `ACTUAL_POOL_PRICE` (in CAD/MWh).
  - NEVER uses `HOUR_AHEAD_POOL_PRICE_FORECAST` or `ACTUAL_AIL`.
  - NEVER applies any FX multiplier (already in CAD/MWh), spike clipping, or interpolation.
  - `Date_local` and cyclic time encodings (`h`, `week`, `month`) are computed in IANA `America/Edmonton` (MST/MDT).
"""
import argparse
import hashlib
import json
import math
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

AESO_BULK_URL = (
    "https://www.aeso.ca/assets/Uploads/data-requests/"
    "Hourly_Metered_Volumes_and_Pool_Price_and_AIL_2020-Jul2025.csv"
)
RAW_AESO_SHA256 = "6fbd272eb2db3638e86b22fa7965474cbcb91a946257abef232529db0c5f62da"
TZ_EDMONTON = "America/Edmonton"
AB_YEARS = {2021: 8760, 2022: 8760, 2023: 8760, 2024: 8784}
REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = REPO_ROOT / "manifests" / "dataset_manifest.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def edmonton_calendar_features(dates_utc: pd.Series) -> pd.DataFrame:
    local = dates_utc.dt.tz_convert(TZ_EDMONTON)
    h = local.dt.hour
    week = local.dt.isocalendar().week.astype(int)
    month = local.dt.month
    return pd.DataFrame({
        "Date_local": local,
        "h": h,
        "cos_h": np.cos(2.0 * math.pi * h / 23.0),
        "sin_h": np.sin(2.0 * math.pi * h / 23.0),
        "week": week,
        "cos_w": np.cos(2.0 * math.pi * week / 52.0),
        "sin_w": np.sin(2.0 * math.pi * week / 52.0),
        "month": month,
        "cos_m": np.cos(2.0 * math.pi * month / 12.0),
        "sin_m": np.sin(2.0 * math.pi * month / 12.0),
    })


def compare_against_reference_csv(built_csv: Path, ref_csv: Path, expected_sha256: str) -> dict:
    """Explicitly compare a built CSV column-by-column against a SHA256-verified reference CSV."""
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


def build_alberta_from_raw(
    raw_csv: Path,
    out_dir: Path,
    verify_manifest: bool = True,
    reference_data_root: Path = None,
) -> dict:
    df = pd.read_csv(raw_csv, usecols=["Date_Begin_GMT", "ACTUAL_POOL_PRICE"], encoding="utf-8-sig")
    df["Date"] = pd.to_datetime(df["Date_Begin_GMT"], format="%Y-%m-%d %H:%M").dt.tz_localize("UTC")
    df = df.rename(columns={"ACTUAL_POOL_PRICE": "pool_price"})[["Date", "pool_price"]].sort_values("Date")

    expected_hashes = {}
    if verify_manifest and MANIFEST_PATH.is_file():
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        for item in manifest.get("files", []):
            if item["market"] == "AB":
                expected_hashes[int(item["year"])] = item["sha256"]

    results = {}
    for year, exp_rows in AB_YEARS.items():
        sub = df[df["Date"].dt.year == year].drop_duplicates("Date").sort_values("Date").copy()
        if len(sub) != exp_rows:
            raise RuntimeError(f"AB {year}: expected {exp_rows} UTC hours, found {len(sub)}")
        diffs = sub["Date"].diff().dropna()
        if not (diffs == pd.Timedelta(hours=1)).all():
            raise RuntimeError(f"AB {year}: non-contiguous UTC timestamps")
        if not np.isfinite(sub["pool_price"].to_numpy(np.float64)).all():
            raise RuntimeError(f"AB {year}: non-finite pool_price encountered")

        cal = edmonton_calendar_features(sub["Date"])
        table = pd.concat([sub[["Date", "pool_price"]].reset_index(drop=True), cal.reset_index(drop=True)], axis=1)
        table = table[["Date", "Date_local", "pool_price", "h", "cos_h", "sin_h", "week", "cos_w", "sin_w", "month", "cos_m", "sin_m"]]

        yr_dir = Path(out_dir) / "AB" / str(year)
        yr_dir.mkdir(parents=True, exist_ok=True)
        out_csv = yr_dir / f"alberta_{year}_electricity_final.csv"
        lt_kw = "lineterminator" if tuple(int(x) for x in pd.__version__.split(".")[:2]) >= (1, 5) else "line_terminator"
        table.to_csv(out_csv, index=True, encoding="utf-8", **{lt_kw: "\n"})
        obs_sha = sha256_file(out_csv)
        exp_sha = expected_hashes.get(year)
        if exp_sha and obs_sha != exp_sha:
            table.to_csv(out_csv, index=True, encoding="utf-8", **{lt_kw: "\r\n"})
            if sha256_file(out_csv) == exp_sha:
                obs_sha = exp_sha
            else:
                table.to_csv(out_csv, index=True, encoding="utf-8", **{lt_kw: "\n"})
                obs_sha = sha256_file(out_csv)
        cmp_info = None
        if not exp_sha:
            match_str = ""
        elif obs_sha == exp_sha:
            match_str = " [SHA256 EXACT MATCH]"
        else:
            ref_csv = None
            if reference_data_root is not None:
                cand_ref = Path(reference_data_root) / "AB" / str(year) / f"alberta_{year}_electricity_final.csv"
                if not cand_ref.is_file():
                    cand_ref = Path(reference_data_root) / "AB" / "\u5904\u7406\u540e\u6570\u636e" / str(year) / f"alberta_{year}_electricity_final.csv"
                if cand_ref.is_file():
                    ref_csv = cand_ref
            if ref_csv is not None:
                cmp_info = compare_against_reference_csv(out_csv, ref_csv, exp_sha)
                if cmp_info["verified_equivalent"]:
                    match_str = (
                        f" [SHA256 DIFFERS — VERIFIED NUMERICALLY EQUIVALENT against reference CSV: "
                        f"non_trig_max_diff={cmp_info['max_non_trig_diff']:.1e}, "
                        f"trig_cos_sin_max_diff={cmp_info['max_trig_diff']:.2e}, "
                        f"float32_max_diff={cmp_info['max_float32_diff']:.1e}]"
                    )
                else:
                    raise RuntimeError(
                        f"AB {year}: SHA256 mismatch AND content differs from reference CSV: {cmp_info}"
                    )
            else:
                match_str = (
                    f" [SHA256 MISMATCH — UNVERIFIED: observed={obs_sha} != expected={exp_sha}; "
                    f"numeric equivalence was NOT checked because no reference CSV was provided via --reference-data-root]"
                )
        print(f"[AB {year}] Built {out_csv} ({len(table)} rows, mean={table['pool_price'].mean():.3f} CAD/MWh){match_str}")
        results[year] = {
            "path": str(out_csv),
            "rows": len(table),
            "sha256": obs_sha,
            "expected_sha256": exp_sha,
            "sha256_exact_match": (obs_sha == exp_sha) if exp_sha else None,
            "reference_comparison": cmp_info,
        }
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-csv", type=Path, default=Path("data/raw/AB/aeso_hourly_2020_jul2025.csv"))
    ap.add_argument("--download", action="store_true", help="Download the 51.7 MB official AESO bulk CSV automatically")
    ap.add_argument("--out-dir", type=Path, default=Path("data"))
    ap.add_argument(
        "--reference-data-root",
        type=Path,
        help="Optional directory holding SHA256-locked reference CSVs for explicit column-wise verification on hash mismatch",
    )
    args = ap.parse_args()

    if args.download and not args.raw_csv.is_file():
        args.raw_csv.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading AESO bulk CSV from {AESO_BULK_URL} ...")
        req = urllib.request.Request(AESO_BULK_URL, headers={"User-Agent": "bess-drl-repro/1.0"})
        with urllib.request.urlopen(req, timeout=180) as resp:
            args.raw_csv.write_bytes(resp.read())
        print(f"Downloaded {args.raw_csv} ({args.raw_csv.stat().st_size / (1024*1024):.2f} MB)")

    if not args.raw_csv.is_file():
        raise SystemExit(
            f"Missing raw AESO CSV at {args.raw_csv}. Pass --download or download manually from:\n  {AESO_BULK_URL}"
        )
    raw_sha = sha256_file(args.raw_csv)
    print(f"Raw AESO CSV SHA256: {raw_sha} (matches reference: {raw_sha == RAW_AESO_SHA256})")
    build_alberta_from_raw(args.raw_csv, args.out_dir, reference_data_root=args.reference_data_root)


if __name__ == "__main__":
    main()
