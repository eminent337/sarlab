# Benchmarks & Validation

All accuracy claims are verified against **real satellite data** and analytical ground truth.

| Benchmark | Result |
|---|---|
| **POEORB Cubic Hermite Orbit** | `< 5 mm` midpoint position error, `< 0.001 m/s` velocity error |
| **2048×2048 `complex64` Baran–Goldstein** (Tesla T4) | `1.126s` GPU vs `1.823s` CPU (`1.62×` speedup), `0.0 rad` diff |
| **1024×1024 FFT Coregister** (Tesla T4) | `0.278s` GPU vs `0.360s` CPU (`1.29×` speedup) |
| **Mount Etna 2018 Eruption** (`20181222_20181228`, `400×500` px) | Residues `1,939 → 979` (`49.5%` drop); masked `snaphu-py-mcf` vs COMET-LiCSAR: **`r = 0.9996`, `RMSE = 0.172 rad (0.76 mm)`** |
| **Mount Etna 2026 Closed Triangle + DEM** (`20261018–20261030`) | Residues `5,495 → 100` (`98.2%` drop); `snaphu-py-mcf`: **`r = 0.9956`, `RMSE = 0.167 rad (0.74 mm)`**; closure `passed=True` (`RMS = 0.232 rad`); Doin DEM std `1.648 → 1.137 rad` |
| **Mount Etna 6-Pair Variable-Date SBAS Network** (`20261012–20261105`, 6d+12d) | **`4/4` triangles passed** (`RMS 0.328–0.577 rad`); `sbas-wls` **`gamma_temp = 0.9845`**; spatiotemporal APS std **`17.25 → 3.11 mm`** |
| **Mount Etna ASC+DESC Per-Pixel ENU Plate Motion** (`044A` + `124D`, `118,751` px) | Exact Eurasian plate recovery: **`V = -2.00 ± 2.66 mm/yr`, `E = +22.96 ± 3.58 mm/yr`** |
| **NASA NISAR L2 `GUNW`** (Live 2.31 GB, `17,640×17,892`) | Lazy-sliced **`16.0 MB / 2,307 MB`**, `EPSG:32642`, `λ = 0.24393 m` (`1.229 GHz`), `ionospherePhaseScreen` applied; wrapped → Baran–Goldstein **`3,297 → 20` residues (`99.4%` drop)** → `snaphu-py-mcf` (`0.74s`) |
| **NASA NISAR L2 `GCOV`** (Live 2.11 GB, `17,640×17,892`) | Lazy-sliced **`18.1 MB / 2,114 MB`**, `HH = -10.18 dB`, Refined Lee speckle var `9.986 → 6.289`, L-band RVI **`0.803`** |
| **NASA NISAR L2 `GSLC`** (Live 12.46 GB, `70,560×35,784`) | Lazy-sliced **`8.65 MB / 12,461 MB`**, `complex64`, `EPSG:32642`, `λ = 0.24393 m`, `65,536` valid complex pixels |
| **NASA OPERA `DISP-S1`** (Live 407 MB, `7,241×9,831`) | Lazy-sliced **`9.18 MB / 407 MB`**, `EPSG:32612`, `λ = 0.05547 m`, `recommended_mask` applied (`mean = -2.4 mm`, `std = 1.3 mm`) |
| **NASA ARIA `S1-GUNW`** (Live Mount Etna, `2,381×3,987`) | `EPSG:4326`, `λ = 0.05547 m`, `65,536` valid px, `coh_mean = 0.398` |
