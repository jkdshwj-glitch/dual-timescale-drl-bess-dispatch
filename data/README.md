# Dataset Directory Layout

Place the hourly processed CSV files under `data/` (or set the `BESS_DATA_ROOT` environment variable) using the following layout:

```text
data/
├── DE/
│   ├── 2021/
│   │   ├── all_data_2021.csv
│   │   └── ind_demand_shift_2021.csv
│   ├── 2022/
│   │   ├── all_data_2022.csv
│   │   └── ind_demand_shift_2022.csv
│   ├── 2023/
│   │   ├── all_data_2023.csv
│   │   └── ind_demand_shift_2023.csv
│   ├── 2024/
│   │   ├── all_data_2024.csv
│   │   └── ind_demand_shift_2024.csv
│   └── 2025/
│       ├── all_data_2025.csv
│       └── demand_2025.csv
└── AB/
    ├── 2021/alberta_2021_electricity_final.csv
    ├── 2022/alberta_2022_electricity_final.csv
    ├── 2023/alberta_2023_electricity_final.csv
    └── 2024/alberta_2024_electricity_final.csv
```

## Column Schema & Public Data Sources

- **Germany (`DE`, 2021–2025; `8,760 h` per non-leap year, `8,784 h` in 2024)**:
  - `all_data_<year>.csv`: `Date` (UTC hourly timestamp), `pool_price` (day-ahead wholesale price from German Bundesnetzagentur SMARD), `pv_power` & `wind_power` (northern Germany `54.2° N, 8.9° E` generation profiles via Renewables.ninja), and cyclic calendar encodings `cos_h, sin_h, cos_w, sin_w, cos_m, sin_m`.
  - `ind_demand_shift_<year>.csv` (and `demand_2025.csv`): `demand` (behind-the-meter single-shift industrial load profile in kW; converted to MW in `src/datasets.py`).
- **Alberta (`AB`, 2021–2024; `8,760 h` per non-leap year, `8,784 h` in 2024)**:
  - `alberta_<year>_electricity_final.csv`: `Date` (UTC hourly timestamp), `pool_price` (hourly wholesale pool price in `CAD/MWh` from the Alberta Electric System Operator, AESO), and cyclic calendar encodings `cos_h, sin_h, cos_w, sin_w, cos_m, sin_m`.
