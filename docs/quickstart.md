# Quickstart

## Installation

```bash
pip install "sarlab[mcf]"     # Pure-Python engine + pure-C Stanford SNAPHU MCF
pip install "sarlab[gpu]"     # Optional PyTorch-CUDA acceleration
pip install "sarlab[docs]"    # Local MkDocs Material documentation
```

## Real Wrapped-Phase Processing (COMET-LiCSAR)

```python
import sarlab

ifg = sarlab.read_interferogram(
    "20181222_20181228.geo.diff_unfiltered_pha.tif",
    "20181222_20181228.geo.cc.tif",
    bounds=(14.75, 37.55, 15.25, 37.95),
    zero_is_nodata=True,
)
filt = sarlab.goldstein_filter(ifg, alpha=0.75, adaptive=True, device="auto")
unw = sarlab.phase_unwrap(filt, mode="auto", coherence_threshold=0.35, output_units="rad")
sarlab.write_geotiff(unw, "unwrapped_rad.tif")
```

## CLI Tiled Unwrapping

```bash
sarlab unwrap wrapped.tif --coherence cc.tif --cost defo --ntiles 2,2 --nproc 2 --units mm -o defo_mm.tif
```
