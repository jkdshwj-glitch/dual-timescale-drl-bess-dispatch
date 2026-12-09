# Frozen Model Checkpoints & Dispatch Ledgers Release Guide

To keep regular Git clones fast and well within GitHub's `100 MB` per-file / `2 GB` push limits, **large binary model weights and compressed hourly dispatch ledgers are NOT committed into regular Git history** (see `.gitignore`). Instead:
- Exact per-file `SHA256` fingerprints, byte sizes, and reference scores for all `460` primary production runs (`1,068` checkpoints, `7,456` evaluation windows) are tracked in [`../manifests/runs_manifest_460.json`](../manifests/runs_manifest_460.json) and [`../manifests/evaluations_manifest_460.csv`](../manifests/evaluations_manifest_460.csv).
- Exact per-file `SHA256` fingerprints for all `130` protocol-isolated NVIDIA RTX 4090 ablation runs (`250` checkpoints across all 7 groups `B0`, `B0-L`, `FLAT-P`, `B3-Z`, `MM-P`, `B3`, `MM-P-Z` for Main Table 7 and Tables S18–S20) are tracked in [`../manifests/ablation_rtx4090_manifest.json`](../manifests/ablation_rtx4090_manifest.json) and [`../manifests/ablation_rtx4090_checkpoints.csv`](../manifests/ablation_rtx4090_checkpoints.csv).
- Exact release-bundle filenames and `SHA256` checksums are tracked in [`../manifests/release_bundles_manifest.json`](../manifests/release_bundles_manifest.json) and [`../manifests/RELEASE_SHA256SUMS.txt`](../manifests/RELEASE_SHA256SUMS.txt).

> **Current Public Hosting Status (`STAGED_LOCALLY_PENDING_PUBLIC_UPLOAD`)**: All `10` complete paper archive volumes (`8` primary 460-run volumes [`7.875 GB`] + `2` RTX 4090 ablation volumes [`2.200 GB`] = `10.075 GB` total, every volume `< 1.44 GB`) plus the optional `119.41 MB` 8-run smoke subset and `SHA256SUMS.txt` have been packaged, Windows-path verified, and checksummed locally, and are ready for upload to **Zenodo** (archival DOI) and/or **GitHub Releases** (`v1.0.0`) upon final release publication.

---

## 1. Complete Release Bundle Inventory & SHA256 Checksums (`590` Runs, `1,318` Checkpoints)

Every archive extracts cleanly into `./artifacts/` (POSIX relative paths, Windows `MAX_PATH`-safe) with zero overlapping paths across the `10` full-paper volumes:

| Archive Filename | Role | Runs | Checkpoints | Archive Size | `SHA256` |
|---|---|---:|---:|---:|---|
| `bess_drl_460_wave0_baselines.tar.gz` | Primary 460-run (Vol. 1/8) | 18 | 0 | `35.60 MB` (`0.0348 GB`) | `01d9f212dc8febb1227b0f91245484894b440625da28e23e13ba39b5c7581ead` |
| `bess_drl_460_wave1_dqn_DE.tar.gz` | Primary 460-run (Vol. 2/8) | 50 | 100 | `1,169.94 MB` (`1.1425 GB`) | `1b5eee9eeab3b9c00eeb1dae2efceb660858c549e54075201bf380d169956cfa` |
| `bess_drl_460_wave1_dqn_AB_B0.tar.gz` | Primary 460-run (Vol. 3/8) | 40 | 80 | `772.93 MB` (`0.7548 GB`) | `c571505c3ea2f895095541267538308abd7e39a62a8572d695a18458c3034ccf` |
| `bess_drl_460_wave1_dqn_AB_B3.tar.gz` | Primary 460-run (Vol. 4/8) | 40 | 80 | `749.51 MB` (`0.7319 GB`) | `4b217372af56e61429dc6b79dcfc0f17dd9fec1308a38fef564a958b0893b754` |
| `bess_drl_460_wave2_ft.tar.gz` | Primary 460-run (Vol. 5/8) | 80 | 160 | `1,423.74 MB` (`1.3904 GB`) | `9f4ecf48add792cce32e9bfdd858115155c6cb9d0003f668852fa0013e886fa4` |
| `bess_drl_460_wave3a_ddqn.tar.gz` | Primary 460-run (Vol. 6/8) | 50 | 100 | `1,010.87 MB` (`0.9872 GB`) | `a8b7b775c7a53994090dee9269d98dfd3e96b6b09d169b47be934f9eabe9706e` |
| `bess_drl_460_wave3b_ppo.tar.gz` | Primary 460-run (Vol. 7/8) | 92 | 368 | `1,427.07 MB` (`1.3936 GB`) | `0180184b5fc8bb17de065ce2535632cf8ca27cfd53b65d2499613230bc629991` |
| `bess_drl_460_wave3c_sac.tar.gz` | Primary 460-run (Vol. 8/8) | 90 | 180 | `1,474.28 MB` (`1.4397 GB`) | `94e862bd7358095a614a4054b922e9152bb2a512d241002ee0bc333bb2f9c867` |
| **Primary 460-Run Subtotal (8 Volumes)** | **All 460 production runs** | **460** | **1,068** | **`7.875 GB`** | Every volume `< 1.44 GB` (`< 2.0 GB` GitHub Release cap) |
| `bess_drl_rtx4090_ablation_AB_70runs.tar.gz` | RTX 4090 Ablation (Vol. 1/2) | 70 | 140 | `1,235.67 MB` (`1.2067 GB`) | `86fccdca8c11e288295e0007cc147d5da4bb6c7b08922c401c2052da7e9e3194` |
| `bess_drl_rtx4090_ablation_DE_60runs.tar.gz` | RTX 4090 Ablation (Vol. 2/2) | 60 | 110 | `1,016.41 MB` (`0.9926 GB`) | `fd4e6ec501252ea6ecab2d16f0f35f51ed5b94e21c5a3b2d66393fa9993efffb` |
| **Complete Paper Total (10 Volumes)** | **Primary 460 + RTX 4090 Ablation** | **590** | **1,318** | **`10.075 GB`** | **Zero missing paper checkpoints** (`DE 2025 B0-L` is `N/A` by protocol) |
| `bess_drl_460_smoke_subset_8runs.tar.gz` | Optional quick smoke subset | 8 | 14 | `119.41 MB` (`0.1166 GB`) | `2167f5902114b22cecd747d4f21d30f61de6d3d5b5ea9c9aca6714207799a881` |

> **Note on bundled Git metadata:** All `9` frozen source-year `H_train=[0,5088)` `scaler.json` files (`manifests/frozen_scalers/`), the complete 460-run and RTX 4090 manifests (`manifests/`), all 22 official summary/reference tables (`reference/`, `3.84 MB`), and the 5 MIT synthetic German demand CSVs (`data/DE/*/*.csv`, `1.03 MB`) **are already bundled directly in this Git repository**.

---

## 2. Download, Checksum Verification & Extraction Instructions

Once the release bundles are published under GitHub Releases (`https://github.com/jkdshwj-glitch/dual-timescale-drl-bess-dispatch/releases`) or the archival Zenodo DOI record:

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

# Option A: Full 460-run primary suite (enables full verify, Track A & Track B)
for f in downloads/bess_drl_460_wave*.tar.gz; do
  tar -xzf "$f" -C artifacts
done

# Option B: Also extract the complete 130-run RTX 4090 ablation suite (Main Table 7 & Tables S18-S20)
tar -xzf downloads/bess_drl_rtx4090_ablation_AB_70runs.tar.gz -C artifacts
tar -xzf downloads/bess_drl_rtx4090_ablation_DE_60runs.tar.gz -C artifacts

# Option C: Lightweight 8-run representative subset (for rapid Track B smoke verification only)
tar -xzf downloads/bess_drl_460_smoke_subset_8runs.tar.gz -C artifacts
```

Expected layout after full extraction:

```text
artifacts/
├── wave0/{queue_allocations.json, accepted/wave0_<MARKET>_<YEAR>_<WINDOW>/...}
├── wave1/{queue_allocations.json, accepted/wave1_<MARKET>_dqn_<ARCH>_src<YEAR>_seed<SEED>/...}
├── wave2/{queue_allocations.json, accepted/wave2_<MARKET>_ft_B3_src<YEAR>_seed<SEED>_base<BASE>_<PCT>pct/...}
├── wave3a/{queue_allocations.json, accepted/wave3a_<MARKET>_ddqn_<ARCH>_src<YEAR>_seed<SEED>/...}
├── wave3b/{queue_allocations.json, accepted/wave3b_<MARKET>_ppo_<ARCH>_src<YEAR>_seed<SEED>/...}
├── wave3b_preflight/{queue_allocations.json, accepted/...}
├── wave3c/{queue_allocations.json, accepted/wave3c_<MARKET>_sac_<ARCH>_src<YEAR>_seed<SEED>/...}
└── rtx4090/
    ├── ab_5g/{runs/AB/2022/..., evaluations/AB/..., results/..., locks/...}     # AB-B0, B3, FLAT-P, MM-P, B3-Z (50 runs)
    ├── b0l/{runs/{AB,DE}/2022/..., evaluations/{AB,DE}/..., results/..., locks/...} # AB-B0-L (10) & DE-B0-L (5)
    ├── mmpz/{runs/{AB,DE}/2022/..., evaluations/{AB,DE}/..., results/..., locks/...} # AB/DE-MM-P-Z (15 runs, Table S20)
    ├── de_3g/{runs/DE/{2022,2023}/..., evaluations/DE/..., results_post/..., locks/...} # DE-FLAT-P, MM-P, B3-Z (30 runs)
    └── de_b0b3/{sources/{2022_H,2023_H}/{B0,B3}/..., reused_meta/{2022,2023}/{B0,B3}/...} # DE-B0, DE-B3 (20 runs)
```

### 2.3 Verify Extracted Contents With `reproduce.py verify`

Full SHA256 verification is enabled **by default** and returns exit code `0` (`status = PASS`) **only** when all 14 datasets, all 9 bundled scalers, all 460 run directories (`run_meta.json`, `evaluations.json`, `scaler.json`, `candidates.json`), and all 1,068 checkpoints match their exact `SHA256` digests:

```bash
# Complete 460-run verification (Option A)
python reproduce.py verify --data-root data --artifacts-root artifacts --output-dir outputs/repro_audit

# Scoped 8-run smoke subset verification (Option C; emits SCOPED_SUBSET_PASS, never full-suite PASS)
python reproduce.py verify --data-root data --artifacts-root artifacts \
  --run-ids wave0_AB_2024_full wave0_DE_2025_full \
            wave1_AB_dqn_B3_src2022_seed101 wave1_DE_dqn_B3_src2023_seed101 \
            wave2_AB_ft_B3_src2023_seed101_base2022_10pct \
            wave3a_DE_ddqn_B3_src2022_seed101 wave3b_AB_ppo_B3_src2022_seed101 \
            wave3c_AB_sac_B3_src2022_seed101 \
  --output-dir outputs/repro_smoke
```

---

## 3. RTX 4090 Ablation Verification Summary

All `14/14` `(market, 2022, group)` cohorts (`B0`, `B0-L`, `FLAT-P`, `B3-Z`, `MM-P`, `B3`, `MM-P-Z` × `{DE, AB}`) in `bess_drl_rtx4090_ablation_{AB_70runs,DE_60runs}.tar.gz` have been verified to unpack cleanly on Windows (`max_path_len <= 113`) and load directly via `DQN.load(..., device="cpu")` using `src/compat.py`. Six representative cross-year frozen replays (`AB-B3`, `AB-MM-P`, `AB-B0-L`, `DE-B3`, `DE-B0-L`, `DE-FLAT-P`) were verified against their archived RTX 4090 reference scores (`max |diff| = 1.513e-09 CAD <= 1e-6 CAD`). Full end-to-end replay across all `130` RTX 4090 runs has not been re-executed; all `130` runs' original per-seed evaluation JSONs and summary tables (`reference/ablation_rtx4090/`) are included.
