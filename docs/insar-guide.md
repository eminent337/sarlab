# InSAR Engineering Guide

## 1. Network Loop-Closure QA (LiCSBAS Standard)

```python
qa = sarlab.network_loop_closure(interferograms, date_pairs, tolerance_rad=1.5, remove_offset=True)
print(qa["passed"], qa["flagged_interferograms"])
```

## 2. Variable-Date SBAS Time Series (WLS + NSBAS)

```python
ts = sarlab.sbas_timeseries(
    interferograms,
    date_pairs=[(0, 1), (1, 2), (0, 2), (2, 3)],
    dates=["2026-10-12", "2026-10-18", "2026-10-24", "2026-11-05"],
    auto_reference=True,
    weighting="coherence",
)
ts_clean = sarlab.spatiotemporal_filter(ts, spatial_sigma_px=3.0, temporal_sigma_days=30.0)
pt = ts_clean.point_timeseries(lon=15.0, lat=37.75)
ts_clean.save_hdf5("etna_timeseries.h5")
```

## 3. Per-Pixel ENU LOS Decomposition

```python
vert = sarlab.los_decompose(
    asc_vel,
    desc_vel,
    asc_enu=(asc_E, asc_N, asc_U),
    desc_enu=(desc_E, desc_N, desc_U),
    output_component="vertical",
)
```

## 4. Multi-Mission Readers (NISAR L2 `GUNW`/`GCOV`/`GSLC`, OPERA, ARIA)

```python
# Auto-dispatch by HDF5/NetCDF-4 schema (LSAR or SSAR)
gunw  = sarlab.read_nisar_gunw("NISAR_L2_PR_GUNW.h5", apply_ionosphere=True)
gcov  = sarlab.read_nisar_gcov("NISAR_L2_PR_GCOV.h5", term="HHHH")
gslc1 = sarlab.read("NISAR_L2_PR_GSLC_1.h5")
gslc2 = sarlab.read("NISAR_L2_PR_GSLC_2.h5")
ifg   = sarlab.interferogram(gslc1, gslc2)  # true L-band / S-band complex interferogram!

opera = sarlab.read("OPERA_L3_DISP-S1.nc")   # auto-dispatches read_opera_disp
aria  = sarlab.read("S1-GUNW.nc")            # auto-dispatches read_aria_gunw
```
