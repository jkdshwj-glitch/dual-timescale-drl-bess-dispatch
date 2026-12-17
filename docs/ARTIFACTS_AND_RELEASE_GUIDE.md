# Frozen Model Checkpoints & Dispatch Ledgers Release Guide

> **Manuscript-to-Archive Encoder Terminology Note**: In the finalized manuscript, encoders are named **`CDTF`** (`B3`), **`FS4`** (`B0`), **`FS24`** (`B0-L`; `DE 2025` is `N/A` by protocol), and **`CDTF-Z`** (`B3-Z`), while `FLAT-P`, `MM-P`, and `MM-P-Z` keep identical names. Immutable Release `v1.0.0` `.tar.gz` bundles and manifest CSVs retain archival directory names (`B3`, `B0`, `B0-L`, `B3-Z`) to preserve exact `SHA256` verification.

To keep regular Git clones fast and well within GitHub's `100 MB` per-file / `2 GB` push limits, **large binary model weights and compressed hourly dispatch ledgers are NOT committed into regular Git history** (see `.gitignore`). Instead:
- Exact per-file `SHA256` fingerprints, byte sizes, and reference scores for all `368` primary production runs (`700` checkpoints, `4,632` evaluation windows) are tracked in [`../manifests/runs_manifest_368.json`](../manifests/runs_manifest_368.json) and [`../manifests/evaluations_manifest_368.csv`](../manifests/evaluations_manifest_368.csv).
- Exact per-file `SHA256` fingerprints for all `130` protocol-isolated NVIDIA RTX 4090 ablation runs (`250` checkpoints across all 7 groups `FS4` [`B0`], `FS24` [`B0-L`], `FLAT-P`, `CDTF-Z` [`B3-Z`], `MM-P`, `CDTF` [`B3`], `MM-P-Z` for Main Table 7 and Tables S17–S19) are tracked in [`../manifests/ablation_rtx4090_manifest.json`](../manifests/ablation_rtx4090_manifest.json) and [`../manifests/ablation_rtx4090_checkpoints.csv`](../manifests/ablation_rtx4090_checkpoints.csv).
- Exact release-bundle filenames and `SHA256` checksums are tracked in [`../manifests/release_bundles_manifest.json`](../manifests/release_bundles_manifest.json) and [`../manifests/RELEASE_SHA256SUMS.txt`](../manifests/RELEASE_SHA256SUMS.txt).

> **Public Hosting Status (`PUBLISHED_ON_GITHUB_RELEASES_V1.0.0`)**: All `9` complete paper archive volumes (`7` primary 368-run volumes [`6.481 GB`] + `2` RTX 4090 ablation volumes [`2.199 GB`] = `8.681 GB` total, every volume `< 1.44 GB`) plus the optional `104.19 MB` 7-run smoke subset, `SHA256SUMS.txt`, and `release_bundles_manifest.json` are **publicly hosted on GitHub Release `v1.0.0`**:  
> `https://github.com/jkdshwj-glitch/dual-timescale-drl-bess-dispatch/releases/tag/v1.0.0`
>
> **Companion Zenodo Dataset Archive (Version 1.0)**: Ready-to-run processed German hourly inputs (`2021–2025`) and the automated Alberta (`2021–2024`) reconstruction/verification workflow are permanently archived on Zenodo at [`https://doi.org/10.5281/zenodo.25337564`](https://doi.org/10.5281/zenodo.25337564).

---

## 1. Complete Release Bundle Inventory & SHA256 Checksums (`498` Runs, `950` Checkpoints)

Every archive extracts cleanly into `./artifacts/` (POSIX relative paths, Windows `MAX_PATH`-safe) with zero overlapping paths across the `9` full-paper volumes:

| Archive Filename | Role | Runs | Checkpoints | Archive Size | `SHA256` |
|---|---|---:|---:|---:|---|
| `bess_drl_368_wave0_baselines.tar.gz` | Primary 368-run (Vol. 1/7) | 18 | 0 | `35.60 MB` (`0.0348 GB`) | `01d9f212dc8febb1227b0f91245484894b440625da28e23e13ba39b5c7581ead` |
| `bess_drl_368_wave1_dqn_DE.tar.gz` | Primary 368-run (Vol. 2/7) | 50 | 100 | `1,169.94 MB` (`1.1425 GB`) | `1b5eee9eeab3b9c00eeb1dae2efceb660858c549e54075201bf380d169956cfa` |
| `bess_drl_368_wave1_dqn_AB_B0.tar.gz` | Primary 368-run (Vol. 3/7) | 40 | 80 | `772.93 MB` (`0.7548 GB`) | `c571505c3ea2f895095541267538308abd7e39a62a8572d695a18458c3034ccf` |
| `bess_drl_368_wave1_dqn_AB_B3.tar.gz` | Primary 368-run (Vol. 4/7) | 40 | 80 | `749.51 MB` (`0.7319 GB`) | `4b217372af56e61429dc6b79dcfc0f17dd9fec1308a38fef564a958b0893b754` |
| `bess_drl_368_wave2_ft.tar.gz` | Primary 368-run (Vol. 5/7) | 80 | 160 | `1,423.74 MB` (`1.3904 GB`) | `9f4ecf48add792cce32e9bfdd858115155c6cb9d0003f668852fa0013e886fa4` |
| `bess_drl_368_wave3a_ddqn.tar.gz` | Primary 368-run (Vol. 6/7) | 50 | 100 | `1,010.87 MB` (`0.9872 GB`) | `a8b7b775c7a53994090dee9269d98dfd3e96b6b09d169b47be934f9eabe9706e` |
| `bess_drl_368_wave3c_sac.tar.gz` | Primary 368-run (Vol. 7/7) | 90 | 180 | `1,474.28 MB` (`1.4397 GB`) | `94e862bd7358095a614a4054b922e9152bb2a512d241002ee0bc333bb2f9c867` |
| **Primary 368-Run Subtotal (7 Volumes)** | **All 368 production runs** | **368** | **700** | **`6.481 GB`** | Every volume `< 1.44 GB` (`< 2.0 GB` GitHub Release cap) |
| `bess_drl_rtx4090_ablation_AB_70runs.tar.gz` | RTX 4090 Ablation (Vol. 1/2) | 70 | 140 | `1,235.67 MB` (`1.2067 GB`) | `86fccdca8c11e288295e0007cc147d5da4bb6c7b08922c401c2052da7e9e3194` |
| `bess_drl_rtx4090_ablation_DE_60runs.tar.gz` | RTX 4090 Ablation (Vol. 2/2) | 60 | 110 | `1,016.41 MB` (`0.9926 GB`) | `fd4e6ec501252ea6ecab2d16f0f35f51ed5b94e21c5a3b2d66393fa9993efffb` |
| **Complete Paper Total (9 Volumes)** | **Primary 368 + RTX 4090 Ablation** | **498** | **950** | **`8.681 GB`** | **Zero missing paper checkpoints** (`DE 2025 B0-L` is `N/A` by protocol) |
| `bess_drl_368_smoke_subset_7runs.tar.gz` | Optional quick smoke subset | 7 | 10 | `104.19 MB` (`0.1018 GB`) | `c5e30ba2d176688a526631e18b35e3e317e71bfea44592c867d341476c726ff6` |

> **Note on bundled Git metadata:** All `9` frozen source-year `H_train=[0,5088)` `scaler.json` files (`manifests/frozen_scalers/`), the complete 368-run and RTX 4090 manifests (`manifests/`), all 21 official summary/reference tables (`reference/`), and the 5 MIT synthetic German demand CSVs (`data/DE/*/*.csv`, `1.03 MB`) **are already bundled directly in this Git repository**.

---

## 2. Download, Checksum Verification & Extraction Instructions

Once the release bundles are downloaded from GitHub Releases (`https://github.com/jkdshwj-glitch/dual-timescale-drl-bess-dispatch/releases/tag/v1.0.0`):

### 2.1 Verify Downloaded Archives Against `manifests/RELEASE_SHA256SUMS.txt`

Place downloaded `.tar.gz` files into a folder (e.g. `downloads/`):

```bash
# Linux / macOS
cd downloads
sha256sum -c --ignore-missing ../manifests/RELEASE_SHA256SUMS.txt
```

```powershell
# Windows PowerShell
Get-Content manifests\RELEASE_SHA256SUMS.txt | ForEach-Object {
  $parts = $_ -split '\s+'
  $fp = Join-Path "downloads" $parts[1]
  if (Test-Path $fp) {
    $obs = (Get-FileHash $fp -Algorithm SHA256).Hash.ToLower()
    "{0} : {1}" -f $parts[1], ($(if ($obs -eq $parts[0]) { "OK" } else { "MISMATCH" }))
  }
}
```

### 2.2 Extract Into `./artifacts/`

```bash
mkdir -p artifacts

# Option A: Full 368-run primary suite (enables full verify, Track A & Track B)
for f in downloads/bess_drl_368_wave*.tar.gz; do
  tar -xzf "$f" -C artifacts
done

# Option B: Also extract the complete 130-run RTX 4090 ablation suite (Main Table 7 & Tables S17-S19)
tar -xzf downloads/bess_drl_rtx4090_ablation_AB_70runs.tar.gz -C artifacts
tar -xzf downloads/bess_drl_rtx4090_ablation_DE_60runs.tar.gz -C artifacts

# Option C: Lightweight 7-run representative subset (for rapid Track B smoke verification only)
tar -xzf downloads/bess_drl_368_smoke_subset_7runs.tar.gz -C artifacts
```

Expected layout after full extraction:

```text
artifacts/
├── wave0/{queue_allocations.json, accepted/wave0_<MARKET>_<YEAR>_<WINDOW>/...}
├── wave1/{queue_allocations.json, accepted/wave1_<MARKET>_dqn_<ARCH>_src<YEAR>_seed<SEED>/...}
├── wave2/{queue_allocations.json, accepted/wave2_<MARKET>_ft_B3_src<YEAR>_seed<SEED>_base<BASE>_<PCT>pct/...}
├── wave3a/{queue_allocations.json, accepted/wave3a_<MARKET>_ddqn_<ARCH>_src<YEAR>_seed<SEED>/...}
├── wave3c/{queue_allocations.json, accepted/wave3c_<MARKET>_sac_<ARCH>_src<YEAR>_seed<SEED>/...}
└── rtx4090/
    ├── ab_5g/{runs/AB/2022/..., evaluations/AB/..., results/..., locks/...}     # AB-B0, B3, FLAT-P, MM-P, B3-Z (50 runs)
    ├── b0l/{runs/{AB,DE}/2022/..., evaluations/{AB,DE}/..., results/..., locks/...} # AB-B0-L (10) & DE-B0-L (5)
    ├── mmpz/{runs/{AB,DE}/2022/..., evaluations/{AB,DE}/..., results/..., locks/...} # AB/DE-MM-P-Z (15 runs, Table S19)
    ├── de_3g/{runs/DE/{2022,2023}/..., evaluations/DE/..., results_post/..., locks/...} # DE-FLAT-P, MM-P, B3-Z (30 runs)
    └── de_b0b3/{sources/{2022_H,2023_H}/{B0,B3}/..., reused_meta/{2022,2023}/{B0,B3}/...} # DE-B0, DE-B3 (20 runs)
```

### 2.3 Verify Extracted Contents With `reproduce.py verify`

Full SHA256 verification is enabled **by default** and returns exit code `0` (`status = PASS`) **only** when all 14 datasets, all 9 bundled scalers, all 368 run directories (`run_meta.json`, `evaluations.json`, `scaler.json`, `candidates.json`), and all 700 checkpoints match their exact `SHA256` digests:

```bash
# Complete 368-run verification (Option A)
python reproduce.py verify --data-root data --artifacts-root artifacts --output-dir outputs/repro_audit

# Scoped 7-run smoke subset verification (Option C; emits SCOPED_SUBSET_PASS, never full-suite PASS)
python reproduce.py verify --data-root data --artifacts-root artifacts \
  --run-ids wave0_AB_2024_full wave0_DE_2025_full \
            wave1_AB_dqn_B3_src2022_seed101 wave1_DE_dqn_B3_src2023_seed101 \
            wave2_AB_ft_B3_src2023_seed101_base2022_10pct \
            wave3a_DE_ddqn_B3_src2022_seed101 \
            wave3c_AB_sac_B3_src2022_seed101 \
  --output-dir outputs/repro_smoke
```

---

## 3. RTX 4090 Ablation Verification Summary

All `14/14` `(market, 2022, group)` cohorts (`B0`, `B0-L`, `FLAT-P`, `B3-Z`, `MM-P`, `B3`, `MM-P-Z` × `{DE, AB}`) in `bess_drl_rtx4090_ablation_{AB_70runs,DE_60runs}.tar.gz` have been verified to unpack cleanly on Windows (`max_path_len <= 113`) and load directly via `DQN.load(..., device="cpu")` using `src/compat.py`. Six representative cross-year frozen replays (`AB-B3`, `AB-MM-P`, `AB-B0-L`, `DE-B3`, `DE-B0-L`, `DE-FLAT-P`) were verified against their archived RTX 4090 reference scores (`max |diff| = 1.513e-09 CAD <= 1e-6 CAD`). Full end-to-end replay across all `130` RTX 4090 runs has not been re-executed; all `130` runs' original per-seed evaluation JSONs and summary tables (`reference/ablation_rtx4090/`) are included.
