# Nine-Year Multi-Market Dataset Documentation & Acquisition Pipeline

This directory holds legally redistributable synthetic demand series (`data/DE/<YEAR>/`) and receives the processed hourly CSV inputs for the nine-market-year benchmark (**Germany `DE`, 2021–2025**; **Alberta `AB`, 2021–2024**). The ready-to-run processed German hourly dataset and automated Alberta reconstruction/verification workflow are also permanently archived on Zenodo ([`https://doi.org/10.5281/zenodo.25337564`](https://doi.org/10.5281/zenodo.25337564), Version 1.0). Complete cryptographic fingerprints (`SHA256`, row/column counts, and license tags) are recorded in [`../manifests/dataset_manifest.json`](../manifests/dataset_manifest.json).

---

## 1. Expected Directory Layout

```text
data/
├── DE/
│   ├── 2021/
│   │   ├── all_data_2021.csv                 # Built via scripts/data/ (SMARD + Renewables.ninja)
│   │   └── ind_demand_shift_2021.csv         # [BUNDLED IN REPO] Synthetic industrial load (kW)
│   ├── 2022/
│   │   ├── all_data_2022.csv                 # Upstream masa2203/battery-dispatch-with-DRL (germany1)
│   │   └── ind_demand_shift_2022.csv         # [BUNDLED IN REPO] Upstream synthetic load (kW)
│   ├── 2023/
│   │   ├── all_data_2023.csv                 # Built via scripts/data/
│   │   └── ind_demand_shift_2023.csv         # [BUNDLED IN REPO] Synthetic industrial load (kW)
│   ├── 2024/
│   │   ├── all_data_2024.csv                 # Leap year: 8,784 UTC hours (366 days)
│   │   └── ind_demand_shift_2024.csv         # [BUNDLED IN REPO] Synthetic industrial load (kW, 8,784 h)
│   └── 2025/
│       ├── all_data_2025.csv                 # Built via scripts/data/ (20 columns)
│       └── demand_2025.csv                   # [BUNDLED IN REPO] Synthetic industrial load (kW)
└── AB/
    ├── 2021/alberta_2021_electricity_final.csv   # Built from official AESO bulk CSV
    ├── 2022/alberta_2022_electricity_final.csv   # Built from official AESO bulk CSV
    ├── 2023/alberta_2023_electricity_final.csv   # Built from official AESO bulk CSV
    └── 2024/alberta_2024_electricity_final.csv   # Leap year: 8,784 UTC hours (366 days)
```

> `src/config_protocol.py` (`resolve_data_paths`) resolves `data/<MARKET>/<YEAR>/` by default (or `$BESS_DATA_ROOT`) and also transparently accepts legacy `<MARKET>/processed/<YEAR>/` or `<MARKET>/处理后数据/<YEAR>/` layouts.

---

## 2. Provenance, Licensing, and Redistribution Boundaries

| Component | Years | Upstream Source | License / Terms | Distribution in This Repo |
|---|---|---|---|---|
| **DE Synthetic Industrial Demand** (`ind_demand_shift_YYYY.csv`, `demand_2025.csv`) | 2021–2025 | Deterministic single-shift manufacturing facility rule (`seed=22`, `FACTOR=4500`, adapted from `masa2203/battery-dispatch-with-DRL`; Sage & Zhao, *J. Energy Storage*, 2025, `10.1016/j.est.2025.115428`) | **MIT** | **Bundled directly** under `data/DE/2021..2025/` (`1.03 MB` total) + reproducible via `scripts/data/build_de_dataset.py --rebuild-demand`. |
| **DE Day-Ahead Wholesale Electricity Price** (`pool_price`) | 2021–2025 | German Bundesnetzagentur / SMARD (`chart 4169`, DE-LU Day-Ahead Auction, hourly UTC) | **CC BY 4.0** | Automated public API downloader provided in [`../scripts/data/fetch_smard_de.py`](../scripts/data/fetch_smard_de.py). |
| **DE Solar PV, Wind & Temperature** (`pv_power`, `wind_power`, `temperature`, `wind_speed`) | 2021–2025 | Renewables.ninja Point API v1.4 (NASA MERRA-2 reanalysis at `54.2°N, 8.9°E`, Schleswig-Holstein; Pfenninger & Staffell, *Energy* 114, 2016, `10.1016/j.energy.2016.08.060`; Staffell & Pfenninger, *Energy* 114, 2016, `10.1016/j.energy.2016.08.068`; `2022` archived in `masa2203/battery-dispatch-with-DRL`) | **CC BY-NC 4.0** (Non-Commercial) | Not bundled in this MIT repository to respect `CC BY-NC 4.0` commercial-use restrictions (see Zenodo dataset package `10.5281/zenodo.25337564` for compiled non-commercial DE tables, or fetch directly via [`../scripts/data/fetch_renewables_ninja_de.py`](../scripts/data/fetch_renewables_ninja_de.py)). |
| **AB Wholesale Pool Price** (`pool_price`) | 2021–2024 | Alberta Electric System Operator (AESO) official bulk historical report (`Hourly_Metered_Volumes_and_Pool_Price_and_AIL_2020-Jul2025.csv`) | **AESO Website Terms of Use** | Free one-command download & builder (no registration required) provided in [`../scripts/data/build_ab_dataset.py`](../scripts/data/build_ab_dataset.py). |

---

## 3. Exact Schema, Units, FX Conversion, and Timezone / DST Rules

### 3.1 Column Schemas & Physical Units

1. **Germany `all_data_YYYY.csv` (`8,760` rows in 2021/2022/2023/2025; `8,784` rows in leap year 2024)**:
   - **Columns (18 columns in 2021–2024)**:
     `[Unnamed: 0 (0-based integer index), Date, Date_local, pool_price, pv_power, temperature, wind_power, wind_speed, h, cos_h, sin_h, week, cos_w, sin_w, month, cos_m, sin_m, workday]`.
   - **2025 column note (20 columns)**: `all_data_2025.csv` includes two extra precomputed columns (`demand`, `re_power`) at the end. `src/datasets.py` (`_load_cached_df`) **always recomputes** `demand` and `re_power` directly from `demand_2025.csv`, `pv_power`, and `wind_power`, so model inputs are strictly identical across all five years.
   - **Units & internal scaling in `src/datasets.py`**:
     - `pool_price`: **`CAD/MWh`** (**already multiplied once by fixed `1.45 CAD/EUR`** during SMARD preprocessing).
     - `pv_power`: numeric output of a `1 kW` PV query in Renewables.ninja (`kW` per `1 kW` installed = `[0.0, 0.86]`, `loss=0.1, tilt=35°, azim=180°, tracking=0, raw=true`). Following Sage & Zhao (2025), scaling a `1 kW` unit profile by `1,000×` to represent a **`1.0 MW`** industrial rooftop/ground PV installation leaves the numeric column unchanged in **`MW`** (`df["pv_power"]` is NOT divided by `1,000`).
     - `wind_power`: output of one `Siemens SWT-2.3-101` (`capacity=2300 kW`, `height=100 m`, `raw=true`) stored in **`kW`** (`[0.0, 2295.0] kW`). Inside `src/datasets.py`, it is divided by `1000.0` so that summed behind-the-meter renewable power in **`MW`** is:
       `re_power [MW] = pv_power [MW] + wind_power [kW] / 1000.0`.
     - `temperature`: 2-meter air temperature in `°C` (used only when generating synthetic industrial demand; not fed to RL agents).
     - `wind_speed`: hub-height wind speed in `m/s` (metadata column; not fed to RL agents).
2. **Germany `ind_demand_shift_YYYY.csv` (2021–2024) & `demand_2025.csv` (2025)**:
   - **Columns (2 columns)**: `[Unnamed: 0 (0-based index), demand]`.
   - **Unit**: **`kW`** (`mean ≈ 1,470 kW`, `baseload ≈ 370 kW`, `peak ≈ 4,840 kW`). Divided by `1000.0` inside `src/datasets.py` to obtain **`MW`**.
   - **Synthetic generation rule**: Single-shift manufacturing template (`WORKDAY` 24-h profile peaking at `0.93` at 14:00 local time; `WEEKEND` flat `0.10` on Saturdays, Sundays, and 11 German statutory/year-end holidays), plus MERRA-2 temperature step increments (`>25°C`, `>30°C`, `<10°C`, `<0°C`, `<-10°C`, `<-20°C`), multiplied by `Normal(1.0, 0.05)` under `np.random.seed(22)` and scaled by `FACTOR = 4500 kW` (preserving the upstream `masa2203` unused weekly `Normal(1.0, 0.10)` PRNG draw so random-number alignment is exact).
3. **Alberta `alberta_YYYY_electricity_final.csv` (`8,760` rows in 2021–2023; `8,784` rows in leap year 2024)**:
   - **Columns (12 columns)**:
     `[Unnamed: 0 (0-based index), Date, Date_local, pool_price, h, cos_h, sin_h, week, cos_w, sin_w, month, cos_m, sin_m]`.
   - **Unit**: `pool_price` is AESO `ACTUAL_POOL_PRICE` directly in **`CAD/MWh`** (`[0.00, 999.99] CAD/MWh`, zero negative-price hours). `HOUR_AHEAD_POOL_PRICE_FORECAST` and `ACTUAL_AIL` are never used.

### 3.2 Where `EUR -> CAD` (`1.45`) Happens — Strict Anti-Double-Conversion Rule

- **DE (`2021–2025`)**: Raw SMARD prices (`EUR/MWh`) are multiplied by **`1.45` exactly once** inside `scripts/data/fetch_smard_de.py` (or `build_de_dataset.py` when reading `price_eur_mwh`) before writing `pool_price` into `all_data_YYYY.csv`.
- **AB (`2021–2024`)**: Native AESO prices are already settled in `CAD/MWh`; **no FX factor is ever applied**.
- **Downstream safeguard**: Neither `src/datasets.py` nor `src/environments/` multiplies `pool_price` by `1.45`. Furthermore, `src/datasets.py` checks annual `pool_price` means against reference anchors and raises a `ValueError` if an input file appears to have been multiplied by `1.45` a second time.

### 3.3 UTC Timeline, Local DST Handling, Leap-Year 2024, and Missing-Value Policy

- **Master simulation clock (`Date`)**: Every file spans a complete, strictly contiguous **UTC hour-beginning** calendar year (`YYYY-01-01 00:00:00+00:00` to `YYYY-12-31 23:00:00+00:00`, `Δt = 1 h`) with **zero missing timestamps and zero duplicate timestamps**:
  - Common years (`2021, 2022, 2023, 2025`): `365 × 24 = 8,760` hours (`H_train = [0, 5088)`, `H_val = [5088, 6552)`, `H_Q4 = [6552, 8760)` = `2,208` h).
  - Leap year (`2024`, including Feb 29): `366 × 24 = 8,784` hours (`H_train = [0, 5088)`, `H_val = [5088, 6552)`, `H_Q4 = [6552, 8784)` = `2,232` h).
- **Local DST handling (`Date_local` & cyclic encodings)**: Because the simulation index runs in UTC, Daylight Saving Time transitions (spring-forward / fall-back) never drop or duplicate rows. `Date_local` is obtained via `tz_convert("Europe/Berlin")` (`CET`/`CEST`, UTC+1/UTC+2) in DE and `tz_convert("America/Edmonton")` (`MST`/`MDT`, UTC-7/UTC-6) in AB; cyclic encodings use local hour `h ∈ {0..23}` (`cos/sin(2πh/23)`), local ISO week `week` (`cos/sin(2π·week/52)`), and local month `month` (`cos/sin(2π·month/12)`).
- **Missing-value & outlier policy**: All nine years contain **zero missing (`NaN`/`Inf`) observations**. No interpolation, smoothing, or price-spike clipping is performed anywhere; `src/datasets.py` enforces `np.isfinite(...)` and exact UTC `pd.date_range` equality at load time.

---

## 4. Step-by-Step Data Acquisition & Verification Commands

### 4.0 Option A — Official Zenodo Dataset Archive (Version 1.0, Recommended)

For rapid reproduction without requiring a personal Renewables.ninja API token, the complete processed German hourly tables (`2021–2025`, all 10 CSVs, `43,824` hours, `CC BY-NC 4.0`) paired with an automated Alberta (`2021–2024`, `35,064` hours) AESO reconstruction and `SHA256` verification workflow are archived on Zenodo:
- **DOI**: [`https://doi.org/10.5281/zenodo.25337564`](https://doi.org/10.5281/zenodo.25337564) (`[dataset] Y. Liang, Y. Yao, X. Du, 2026`, Version 1.0).
- Downloading the archive, placing/reconstructing its `DE/` and `AB/` folders under `./data/`, and running `python reproduce.py verify --data-root data` matches all 14 locked `SHA256` digests in [`../manifests/dataset_manifest.json`](../manifests/dataset_manifest.json).

---

### 4.1 Option B (Part 1): Alberta (`AB`, 2021–2024) — From-Scratch AESO Download (No Token Required)

```bash
python scripts/data/build_ab_dataset.py --download --out-dir data
```

This downloads the official `51.7 MB` AESO bulk CSV (`SHA256: 6fbd272eb2db3638e86b22fa7965474cbcb91a946257abef232529db0c5f62da`), builds all four annual files `data/AB/2021..2024/alberta_<YEAR>_electricity_final.csv`, and verifies their `SHA256` digests against `manifests/dataset_manifest.json`.

### 4.2 Option B (Part 2): Germany (`DE`, 2021–2025) — From-Scratch Upstream API Build

1. **Synthetic industrial demand (`2021–2025`)**: Already bundled in `data/DE/2021..2025/`.
2. **2022 baseline `all_data_2022.csv`** + **2021/2023/2024/2025 SMARD & Renewables.ninja**:
   ```bash
   # 1. Fetch SMARD DE-LU day-ahead prices (2021, 2023, 2024, 2025; public API, no token)
   python scripts/data/fetch_smard_de.py --years 2021 2023 2024 2025 --out-dir data/raw/DE

   # 2. Fetch DE 2022 baseline from masa2203/battery-dispatch-with-DRL + 2021/2023-2025 ninja PV/wind
   #    (Obtain a free API token at https://www.renewables.ninja/account)
   python scripts/data/fetch_renewables_ninja_de.py --fetch-2022-upstream --years 2021 2023 2024 2025 \
     --token "$RENEWABLES_NINJA_TOKEN" --raw-dir data/raw/DE --data-root data

   # 3. Merge into data/DE/<YEAR>/all_data_<YEAR>.csv and verify SHA256
   for YEAR in 2021 2023 2024 2025; do
     python scripts/data/build_de_dataset.py --year "$YEAR" --raw-dir data/raw/DE --out-dir data
   done
   ```

### 4.3 Verify All 14 Input CSVs Against Locked SHA256 Hashes

```bash
python reproduce.py verify --data-root data
```

| Market | Year | File | Rows × Cols | Expected `SHA256` |
|---|---|---|---:|---|
| DE | 2021 | `all_data_2021.csv` | `8760 × 18` | `1398486146ea722f7f73a1445963363b2098ffcc72d3bec779f70d6783eab50d` |
| DE | 2021 | `ind_demand_shift_2021.csv` *(bundled)* | `8760 × 2` | `5a3b3bf9f2aaec1004a44ad23e4b021f44902c1a7b262563f50379dec36316fa` |
| DE | 2022 | `all_data_2022.csv` | `8760 × 18` | `fd3dbe6375374956a9c4d55bc586de03d0d8a2283ed04c1f7c3faa772d3b239c` |
| DE | 2022 | `ind_demand_shift_2022.csv` *(bundled)* | `8760 × 2` | `25054ea91eba38797e4319ac9bf802a1059e45f0cfffc293565506e8556c91ce` |
| DE | 2023 | `all_data_2023.csv` | `8760 × 18` | `090d43ffa8aee88b9a6e09c008dcf71758b7cf6388aeda76b2b2f585570f9ca2` |
| DE | 2023 | `ind_demand_shift_2023.csv` *(bundled)* | `8760 × 2` | `2eec71e35d5f2f128e4ae47c973daa054cdb5c977b9f2439686d6dda49476621` |
| DE | 2024 | `all_data_2024.csv` | `8784 × 18` | `01a3d79c19f3daac71439c69fc6e9d27e8f792108cd9174b4a3730221c48fef8` |
| DE | 2024 | `ind_demand_shift_2024.csv` *(bundled)* | `8784 × 2` | `df417dd6f3aba4f31cbbd28b4399d54e2b33a887ce66a3a1d65044dabea27908` |
| DE | 2025 | `all_data_2025.csv` | `8760 × 20` | `d6ce8b61959ccb5c4ff93feafa5d9e324cc365f3d46e6833bcdec170e2f277d4` |
| DE | 2025 | `demand_2025.csv` *(bundled)* | `8760 × 2` | `3182eb71fa0f7188c742ab2962425c7c755b80c52daf26e5aa7b09f453f94e6c` |
| AB | 2021 | `alberta_2021_electricity_final.csv` | `8760 × 12` | `595a03619dacb019d2928b410ad1f261481854f8bd747de042ccbd006d2241cb` |
| AB | 2022 | `alberta_2022_electricity_final.csv` | `8760 × 12` | `ea178ce77e3d549729c8f19a21082eed08a25122e1ef15bb55ea799da4355c41` |
| AB | 2023 | `alberta_2023_electricity_final.csv` | `8760 × 12` | `ceaab9b7b401ba80c0b06673392d98a1d6c70cc03cd2ef9540780e9f248c086d` |
| AB | 2024 | `alberta_2024_electricity_final.csv` | `8784 × 12` | `ee67a960bc8c3e1635a6bf835f183560aa8d1f2f0286bfea834012749946f2cc` |
