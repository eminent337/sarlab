# `sarlab`

[![Open In Colab (L2 InSAR)](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/eminent337/sarlab/blob/main/examples/sarlab_real_insar_benchmark.ipynb)
[![Open In Colab (L1 TOPS)](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/eminent337/sarlab/blob/main/examples/sarlab_real_tops_benchmark.ipynb)
[![PyPI version](https://img.shields.io/pypi/v/sarlab.svg)](https://pypi.org/project/sarlab/)
[![CI](https://github.com/eminent337/sarlab/actions/workflows/ci.yml/badge.svg)](https://github.com/eminent337/sarlab/actions/workflows/ci.yml)

Zero-SNAP, zero-Java native Python **SAR & InSAR** processing engine with optional **PyTorch-CUDA GPU acceleration** and pure-C Stanford `snaphu` MCF unwrapping.

## Features
- **Zero Java / zero `gpt` install:** runs natively on NumPy, SciPy, Rasterio, and h5py.
- **25 real operators** including **native Level-1 Sentinel-1 IW TOPS SLC -> Geocoded Interferogram & multi-date `tops_stack` time series** (zero Java, zero ESA SNAP), I/O (`read_interferogram`, full NASA NISAR L2 `LSAR`/`SSAR` support via `read_nisar_gunw` with `apply_ionosphere=True`, `read_nisar_gcov`, and `read_nisar_gslc`, plus `read_opera_disp`, `read_aria_gunw`, HTTP range-request `bounds` reads, `0.0` nodata masking, automatic `uint8` coherence scaling), Sentinel-1 metadata & burst cropping, SAR preprocessing, SAR analytics (flood, CCD, dual-pol indices), interferometry (complex $S_1 \cdot S_2^*$, DEM topo removal, Baran–Goldstein adaptive filtering with `float32` memory-safe mode, coherence-weighted PCG + tiled multi-core masked pure-C Stanford `snaphu` MCF unwrapping, offset-aware `network_loop_closure` QA, Doin/GACOS atmospheric correction), and deformation (variable-date MintPy/LiCSBAS SBAS WLS + NSBAS `TimeSeriesProduct`, `spatiotemporal_filter`, per-pixel ENU `los_decompose` with formal covariance, 2D stratified PS extraction).
- **Transparent CUDA GPU acceleration (`device="auto"`):** batched `torch.fft.fft2` / `ifft2` for Baran–Goldstein phase filtering and FFT sub-pixel coregistration when a CUDA GPU is present (Colab T4/L4/A100), falling back cleanly to SciPy CPU everywhere else.
- **Real Sentinel-1 POEORB/RESORB `.EOF` parsing** with piecewise **cubic Hermite orbit interpolation** (`< 5 mm` midpoint position error) and ECEF perpendicular baseline $B_\perp$.
- **Functional API + Fluent `Graph` API + GraphXML + `sarlab` CLI.**

## Installation

```bash
# Core pure-Python engine (zero external binaries)
pip install sarlab

# With pure-C Stanford SNAPHU Minimum Cost Flow unwrapping (Python 3.9–3.13)
pip install "sarlab[mcf]"

# With optional PyTorch-CUDA GPU acceleration
pip install "sarlab[gpu]"

# With optional Phase 2 raw Level-1 Sentinel-1 IW TOPS SLC backends
pip install "sarlab[tops]"
```

## Quick Start

### Functional API
```python
import sarlab

s1 = sarlab.read("slc_ref.tif")
s2 = sarlab.read("slc_sec.tif")
dem = sarlab.read("copernicus_dem.tif")

coreg = sarlab.coregister(s1, s2, device="auto")
ifg = sarlab.interferogram(coreg)
flat = sarlab.topo_phase_removal(ifg, dem, perp_baseline_m=100.0)
filt = sarlab.goldstein_filter(flat, alpha=0.75, adaptive=True, device="auto")
unw = sarlab.phase_unwrap(filt, mode="auto", output_units="mm")
sarlab.write_geotiff(unw, "deformation_mm.tif")
```

### Raw Level-1 Sentinel-1 IW TOPS `.SAFE.zip` -> Interferogram or Time Series (Zero SNAP)
```python
import sarlab

# Two raw SLCs -> geocoded wrapped interferogram + coherence (auto ESA POEORB + AUTO subswath merge + GPU)
ifg = sarlab.tops_interferogram(
    "S1C_20261024.SAFE.zip",
    "S1D_20261030.SAFE.zip",
    dem="copernicus_glo30.tif",
    subswath="AUTO",
    auto_orbit=True,
    bounds=(14.92, 37.68, 15.08, 37.82),
    geoid_offset_m=41.5,
    device="auto",
)

# Multi-date raw SLC stack -> full HDF5 deformation time series + velocity (one call)
ts = sarlab.tops_stack(
    ["S1_d0.SAFE.zip", "S1_d1.SAFE.zip", "S1_d2.SAFE.zip", "S1_d3.SAFE.zip"],
    dem="copernicus_glo30.tif",
    subswath="AUTO",
    auto_orbit=True,
    max_neighbors=2,
    device="auto",
)
ts.save_hdf5("timeseries.h5")
sarlab.write_geotiff(ts.to_velocity_product(), "velocity_mm_yr.tif")
```

### Real Wrapped-Phase Interferogram (COMET-LiCSAR)
```python
import sarlab

# Stream real wrapped phase (rad) + uint8 coherence scaled to [0, 1]
ifg = sarlab.read_interferogram(
    "20181222_20181228.geo.diff_unfiltered_pha.tif",
    "20181222_20181228.geo.cc.tif",
    bounds=(14.75, 37.55, 15.25, 37.95),
    zero_is_nodata=True,
)
filt = sarlab.goldstein_filter(ifg, alpha=0.75, adaptive=True, device="auto")
unw = sarlab.phase_unwrap(filt, mode="auto", coherence_threshold=0.35, output_units="rad")
```

### Fluent `Graph` API (GraphXML-compatible)
```python
from sarlab import Graph

g = (
    Graph("insar_unwrap")
    .add("read", "Read", scenePath="site.h5")
    .add("ifg", "Interferogram", sources=["read"])
    .add("filt", "GoldsteinFilter", sources=["ifg"], alpha=0.75, adaptive=True)
    .add("unw", "Phase-Unwrap", sources=["filt"], mode="auto", outputUnits="mm")
    .add("write", "Write", sources=["unw"], fileName="unwrapped_mm")
)
xml = g.to_xml()
result = g.run(output_dir="./outputs")
```

### CLI
```bash
sarlab info
sarlab run pipeline.xml --out ./outputs
sarlab unwrap wrapped.tif -o unwrapped_mm.tif --mode auto --units mm
sarlab tops-ifg pri.SAFE.zip sec.SAFE.zip --dem dem.tif -o ifg.tif --subswath AUTO --auto-orbit --device auto
sarlab tops-stack d0.SAFE.zip d1.SAFE.zip d2.SAFE.zip --dem dem.tif -o ts.h5 --subswath AUTO --auto-orbit --velocity-out vel.tif --ps-out ps.geojson
sarlab fetch-orbit S1C 2026-10-24T05:04:00Z
sarlab orbit-info S1A_OPER_AUX_POEORB_OPOD_20250101.EOF
```

## Live Benchmarks (Verified on Google Colab Tesla T4 & Sentinel-1A Mount Etna)

| Benchmark | Result |
|---|---|
| **2048×2048 `complex64` Baran–Goldstein Filter** (Tesla T4, PyTorch 2.14+cu130) | **`1.126s` GPU vs `1.823s` CPU (`1.62×` speedup), `max_phase_diff = 0.000000e+00 rad`** |
| **1024×1024 FFT Coregister** (Tesla T4) | **`0.278s` GPU vs `0.360s` CPU (`1.29×` speedup), identical `(dx=+3.1114, dy=-2.4997)`** |
| **Mount Etna 2018 Eruption Real Wrapped Phase** (`20181222_20181228`, `400×500` px) | Baran–Goldstein **`1,939 → 979` residues (`49.5%` drop)**; masked `snaphu-py-mcf` vs COMET-LiCSAR: **`r = 0.9996`, `RMSE = 0.172 rad (0.76 mm)`** over `138,437` high-coh px |
| **Mount Etna 2026 Real Closed Triangle + DEM** (`20261018–20261030`, `400×500` px) | Baran–Goldstein **`5,495 → 100` residues (`98.2%` drop)**; `snaphu-py-mcf`: **`r = 0.9956`, `RMSE = 0.167 rad (0.74 mm)`**; triangle closure **`passed=True` (`RMS = 0.232 rad`, `0.282%` bad)**; Doin DEM std **`1.648 → 1.137 rad`** |
| **Mount Etna 6-Pair Variable-Date SBAS Network** (`20261012–20261105`, 6d+12d) | **`4/4` triangles passed** (`RMS 0.328–0.577 rad`); `sbas-wls` **`gamma_temp = 0.9845`**; spatiotemporal APS std **`17.25 → 3.11 mm` (`82%` reduction)** |
| **Mount Etna ASC+DESC Per-Pixel ENU Plate Motion** (`044A` + `124D`, `118,751` px) | Exact Eurasian plate recovery: **`V = -2.00 ± 2.66 mm/yr`, `E = +22.96 ± 3.58 mm/yr`** |
| **NASA NISAR L2 `GUNW`** (Live 2.31 GB, `17,640×17,892`) | Lazy-sliced **`16.0 MB / 2,307 MB`**, `EPSG:32642`, exact `λ = 0.24393 m` (`1.229 GHz`), `ionospherePhaseScreen` applied; wrapped → Baran–Goldstein **`3,297 → 20` residues (`99.4%` drop)** → `snaphu-py-mcf` (`0.74s`) |
| **NASA NISAR L2 `GCOV`** (Live 2.11 GB, `17,640×17,892`) | Lazy-sliced **`18.1 MB / 2,114 MB`**, `HH = -10.18 dB`, Refined Lee speckle var `9.986 → 6.289`, L-band RVI **`0.803`** |
| **NASA NISAR L2 `GSLC`** (Live 12.46 GB, `70,560×35,784`) | Lazy-sliced **`8.65 MB / 12,461 MB`**, `complex64`, `EPSG:32642`, `λ = 0.24393 m`, `65,536` valid complex pixels |
| **NASA OPERA `DISP-S1`** (Live 407 MB, `7,241×9,831`) | Lazy-sliced **`9.18 MB / 407 MB`**, `EPSG:32612`, `λ = 0.05547 m`, `recommended_mask` applied (`mean = -2.4 mm`, `std = 1.3 mm`) |
| **S1C/S1D Official ESA Geolocation Grid** (210 GCPs) | **`0.0005 px` azimuth RMS**, **`0.0001 px` (`0.2 mm`) range RMS** |
| **Mount Etna Raw Level-1 S1C/S1D `IW2` vs. COMET-LiCSAR** (`20261024_20261030`) | Deramp BW `0.2849 → 0.1468` (`3.22×` peak); ESD jump `+1.9725 → -0.0004 rad` (`-0.00001 px` = `0.11 mm`, `4,931×` drop); vs. LiCSAR **`circ_corr = 0.9628`, `RMSE = 0.2950 rad (1.30 mm)`, median `0.62 mm`, coherence `r = 0.9291`**; Goldstein → `snaphu-py-mcf` (`6s`) |
| **Mount Etna Real `AUX_POEORB` + `IW1+IW2` Merge** (`20261024_20261030`, `15.17°E` seam) | `IW1` ESD `+0.03151 px` & `IW2` ESD `+0.03130 px` (**agree to `0.00021 px` = `3 mm`**), post-ESD **`+0.10 mm`**; merged **`100,711` px** vs. LiCSAR **`circ_corr = 0.9594`, `RMSE = 1.34 mm`, med `0.67 mm`, `coh_r = 0.8431`** |
| **Mount Etna Real 3-Date Raw `.SAFE` `tops_stack`** (`20261018–20261030`, `auto_orbit=True`) | Real SNAPHU triangle loop closure **`PASSED` (`RMS = 0.1096 rad`, `0.0%` bad px)**; **`mean γ_temp = 0.9993`**; `11,976` valid px HDF5 (`108.9s` CPU) |
| **PyTorch `torch.float64` TOPS Kernels** (`10,000` real Etna pts, `446–3,344 m`) | NumPy & PyTorch both **`0` pts > 1 mm** (`max = 0.10 mm`); cross-backend diff **`1.01e-8 deg` lon, `1.42e-9 deg` lat, `0.68 mm` height**; `geo_to_radar` exact **`0.00 s`** diff |
| **NASA ARIA `S1-GUNW`** (Live Mount Etna, `2,381×3,987`) | `EPSG:4326`, `λ = 0.05547 m`, `65,536` valid px, `coh_mean = 0.398` |

## Real-Satellite Validation Tests

```bash
# Offline unit & regression suite (runs in CI without network or credentials)
pytest -v

# Opt-in live zero-login validation (ESA AUX_POEORB, COMET-LiCSAR, Mount Etna DEM)
SARLAB_RUN_LIVE=1 pytest -v tests/test_real_data_live.py

# Optional full raw Level-1 Sentinel-1 .SAFE(.zip) TOPS & stack test
SARLAB_RUN_LIVE=1 SARLAB_LIVE_SAFE_DIR=/path/to/safes pytest -v tests/test_real_data_live.py
```

## Benchmarks & Standards Alignment
| Stage | Reference Standard |
|---|---|
| `orbit.py` | ESA Sentinel-1 `AUX_POEORB` `.EOF` cubic Hermite interpolation (`< 5 mm` midpoint position error) |
| `goldstein_filter` | Baran et al. (2003) / ESA `s1tbx` coherence-adaptive $\alpha = 1 - \bar{\gamma}$ (batched CUDA FFT optional) |
| `phase_unwrap` | Pure-C Stanford `snaphu` MCF (`snaphu-py`) or built-in Coherence-Weighted PCG + exact $2\pi$ congruence |
| `loop_closure_check` | LiCSBAS / MintPy triangle closure $\phi_{12} + \phi_{23} - \phi_{13} = 2\pi k$ |
| `atmospheric_correction` | MintPy Doin et al. (2009) $1/\cos\theta$ phase-elevation regression + planar ramp + GACOS ZTD |
| `sbas_invert` | MintPy `ifgram_inversion.py` `scipy.linalg.lstsq(cond=1e-5)` + temporal coherence $\gamma_{\text{temp}}$ |
| `los_decompose` | MintPy `asc_desc2horz_vert.py` right-looking ENU matrix + $\sigma_{\text{LOS}}^2(G^T G)^{-1}$ covariance |
| `ps_extract` | HDF5 `UNIT`-aware `m/yr → mm/yr` conversion + GeoJSON output |
