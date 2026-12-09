"""Download Northern Germany (54.2N, 8.9E) solar PV & wind series from Renewables.ninja (CC BY-NC 4.0)
or fetch the 2022 baseline CSV from upstream `masa2203/battery-dispatch-with-DRL` (MIT).

Authoritative Renewables.ninja API parameters (NASA MERRA-2, UTC, raw=true):
  - PV:   lat=54.2, lon=8.9, dataset=merra2, capacity=1 (kW), system_loss=0.1, tracking=0, tilt=35, azim=180, raw=true
  - Wind: lat=54.2, lon=8.9, dataset=merra2, capacity=2300 (kW), height=100 (m), turbine='Siemens SWT-2.3-101', raw=true

Note: Renewables.ninja enforces rate limits and requires a free account API token
from https://www.renewables.ninja/account (passed via `--token` or `$RENEWABLES_NINJA_TOKEN`).
"""
import argparse
import os
import time
import urllib.parse
import urllib.request
from pathlib import Path

NINJA_PV_URL = "https://www.renewables.ninja/api/data/pv"
NINJA_WIND_URL = "https://www.renewables.ninja/api/data/wind"
UPSTREAM_2022_ALL_DATA_URL = (
    "https://raw.githubusercontent.com/masa2203/battery-dispatch-with-DRL/"
    "main/data/germany1/54.2000_8.9000_all_data.csv"
)


def _download_api(url: str, params: dict, token: str, dest: Path) -> None:
    query = urllib.parse.urlencode(params)
    req = urllib.request.Request(
        f"{url}?{query}",
        headers={"Authorization": f"Token {token}", "User-Agent": "bess-drl-repro/1.0"},
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(req, timeout=60) as resp:
        dest.write_bytes(resp.read())
    print(f"Saved {dest} ({dest.stat().st_size / 1024:.1f} KB)")


def fetch_upstream_2022(data_root: Path) -> Path:
    dest = Path(data_root) / "DE" / "2022" / "all_data_2022.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(UPSTREAM_2022_ALL_DATA_URL, headers={"User-Agent": "bess-drl-repro/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        dest.write_bytes(resp.read())
    print(f"[DE 2022 upstream] Saved {dest} ({dest.stat().st_size / 1024:.1f} KB)")
    return dest


def fetch_ninja_year(year: int, token: str, raw_dir: Path) -> tuple:
    yr_dir = Path(raw_dir) / str(year)
    pv_path = yr_dir / f"ninja_pv_54.2000_8.9000_{year}.csv"
    wind_path = yr_dir / f"ninja_wind_54.2000_8.9000_{year}.csv"

    pv_params = dict(
        lat="54.2", lon="8.9",
        date_from=f"{year}-01-01", date_to=f"{year}-12-31",
        dataset="merra2", capacity="1", system_loss="0.1",
        tracking="0", tilt="35", azim="180",
        raw="true", local_time="false", header="true", format="csv",
    )
    wind_params = dict(
        lat="54.2", lon="8.9",
        date_from=f"{year}-01-01", date_to=f"{year}-12-31",
        dataset="merra2", capacity="2300", height="100",
        turbine="Siemens SWT-2.3-101",
        raw="true", local_time="false", header="true", format="csv",
    )
    _download_api(NINJA_PV_URL, pv_params, token, pv_path)
    time.sleep(1.5)
    _download_api(NINJA_WIND_URL, wind_params, token, wind_path)
    return pv_path, wind_path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--years", type=int, nargs="+", default=[2021, 2023, 2024, 2025])
    ap.add_argument("--fetch-2022-upstream", action="store_true", help="Download DE 2022 all_data_2022.csv directly from masa2203/battery-dispatch-with-DRL")
    ap.add_argument("--token", default=os.environ.get("RENEWABLES_NINJA_TOKEN"), help="Renewables.ninja API token (or set $RENEWABLES_NINJA_TOKEN)")
    ap.add_argument("--raw-dir", type=Path, default=Path("data/raw/DE"))
    ap.add_argument("--data-root", type=Path, default=Path("data"))
    args = ap.parse_args()

    if args.fetch_2022_upstream:
        fetch_upstream_2022(args.data_root)

    if args.years:
        if not args.token:
            raise SystemExit("Renewables.ninja API requires --token <TOKEN> (free at https://www.renewables.ninja/account)")
        for idx, yr in enumerate(args.years):
            if idx > 0:
                time.sleep(2.0)
            fetch_ninja_year(yr, args.token, args.raw_dir)


if __name__ == "__main__":
    main()
