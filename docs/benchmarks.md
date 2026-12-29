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
