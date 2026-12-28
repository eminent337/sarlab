# `sarlab`

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/eminent337/sarlab/blob/main/examples/sarlab_etna_benchmark.ipynb)
[![PyPI version](https://img.shields.io/pypi/v/sarlab.svg)](https://pypi.org/project/sarlab/)

Zero-SNAP, zero-Java native Python **SAR & InSAR** processing engine with optional **PyTorch-CUDA GPU acceleration** and pure-C Stanford `snaphu` MCF unwrapping.

## Features
- **Zero Java / zero `gpt` install:** runs natively on NumPy, SciPy, Rasterio, and h5py.
- **23 real operators** across I/O, Sentinel-1 metadata & burst cropping, SAR preprocessing, SAR analytics (flood, CCD, dual-pol indices), interferometry (complex $S_1 \cdot S_2^*$, DEM topo removal, Baran–Goldstein adaptive filtering, coherence-weighted PCG + optional pure-C Stanford `snaphu` MCF unwrapping, LiCSBAS/MintPy loop-closure QA, Doin/GACOS atmospheric correction), and deformation (MintPy-matched SBAS SVD inversion, 2-D LOS decomposition with formal covariance, PS extraction).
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
sarlab orbit-info S1A_OPER_AUX_POEORB_OPOD_20250101.EOF
```

## Live Benchmarks (Verified on Google Colab Tesla T4 & Sentinel-1A Mount Etna)

| Benchmark | Result |
|---|---|
| **2048×2048 `complex64` Baran–Goldstein Filter** (Tesla T4, PyTorch 2.14+cu130) | **`1.126s` GPU vs `1.823s` CPU (`1.62×` speedup), `max_phase_diff = 0.000000e+00 rad`** |
| **1024×1024 FFT Coregister** (Tesla T4) | **`0.278s` GPU vs `0.360s` CPU (`1.29×` speedup), identical `(dx=+3.1114, dy=-2.4997)`** |
| **Mount Etna COMET-LiCSAR Sentinel-1A** (`124D_05166_242921`, `1400×1800` → `256×256` crop) | Full 7-node Graph in **`1.176s`** (`snaphu-py-mcf`, `residues=0`, exact range recovery `[12.74, 13.11] mm`, `1,000` PS GeoJSON points) |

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
