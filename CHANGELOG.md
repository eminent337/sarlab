# Changelog

All notable changes to `sarlab` are documented in this file.
This project adheres to [Semantic Versioning](https://semver.org/).

## [0.2.0] - 2026-12-29

### Added
- **Variable-date SBAS & full time series**: `TimeSeriesProduct`, `sbas_timeseries()`, and upgraded `sbas_invert()` supporting irregular acquisition dates, auto/explicit reference point subtraction (`reference_point`, `reference_lonlat`, `auto_reference`), coherence-weighted least squares (`weighting="coherence"`), graph connectivity checks, automatic NSBAS regularization for disconnected networks, formal OLS velocity standard error (`velocity_std`), `point_timeseries(lon, lat)`, and MintPy/CF-compatible `save_hdf5()`.
- **Network-wide loop-closure QA**: `network_loop_closure()` automatically detects every closed triangle in an SBAS network, handles reversed pair signs, removes per-interferogram unwrapping offsets, and flags corrupted interferograms.
- **Spatiotemporal APS filtering**: `spatiotemporal_filter()` (LiCSBAS Step 16 temporal high-pass + NaN-safe spatial Gaussian low-pass) isolating turbulent atmospheric delays while preserving secular deformation.
- **Per-pixel ENU LOS decomposition**: `los_decompose(..., asc_enu=..., desc_enu=...)` eliminates the 15–25% swath-edge distortion of scalar incidence approximations using per-pixel look vectors (`geo.E/N/U.tif`).
- **Multi-mission HDF5 / NetCDF-4 readers**: native full **NASA-ISRO NISAR Level-2 (`LSAR`/`SSAR`)** support — `read_nisar_gunw()` (with optional `apply_ionosphere=True` `ionospherePhaseScreen` subtraction, `validDataMask` masking, & exact `centerFrequency` wavelength derivation), `read_nisar_gcov()` (dual-pol RTC backscatter), and `read_nisar_gslc()` (complex geocoded SLCs feeding directly into `sarlab.interferogram`) — alongside `read_opera_disp()` (`apply_recommended_mask=True`, `radar_center_frequency`) and `read_aria_gunw()` (`centerFrequency`). All 5 readers support **lazy HDF5 `window`/`bounds` slicing before RAM allocation**, file-like stream inputs, and live verification across real 2026 NASA production archives (up to 12.46 GB GSLC streaming only 8.65 MB).
- **Large-scene scalability**: `snaphu` tiling & multi-core flags (`ntiles`, `tile_overlap`, `nproc`) in `phase_unwrap()`, `Graph`, and CLI (`--coherence`, `--ntiles`, `--nproc`, `--cost`), plus `dtype="auto"|"float32"` memory-safe mode in `goldstein_filter()`.
- **Enterprise engineering standards**: GeoTIFF provenance tags (`SOFTWARE`, `SARLAB_VERSION`, `UNITS`, `ENGINE`, `WAVELENGTH_M`), PEP 561 `py.typed`, GitHub Actions CI matrix (Python 3.10–3.13), `CITATION.cff`, `SECURITY.md`, and MkDocs Material docs site.

## [0.1.4] - 2026-12-29

### Added
- `sarlab.read_interferogram()` with HTTP range-request `bounds` windowing, `0.0` nodata masking, and automatic `uint8` (`0..255`) coherence scaling.
- Velocity/displacement rewrap warning and `strict=True` guard in `sarlab.interferogram()`.
- Masked `snaphu.unwrap(..., mask=valid, cost=...)` dropping Etna 2018 eruption RMSE from `10.23 mm` to `0.76 mm` vs COMET-LiCSAR.
- Offset-aware `loop_closure_check(..., remove_offset=True)` and explicit `method="doin_elevation"` handling.
- Replaced the old `vlos` benchmark notebook with `examples/sarlab_real_insar_benchmark.ipynb`.

## [0.1.3] - 2026-12-28
- Skip linear-ramp detrending on inverted velocity products in `auto` mode.

## [0.1.2] - 2026-12-28
- Prefer `product.units` over stale `unit_attr` in `ps_extract()` and warn on wrapped phase.

## [0.1.1] - 2026-12-28
- 2D stratified PS sampling, companion `temporalCoherence.h5` loading, and detrended metadata propagation.

## [0.1.0] - 2026-12-28
- Initial PyPI release: 23 zero-SNAP SAR/InSAR operators, POEORB Hermite orbits, optional PyTorch-CUDA GPU acceleration, pure-C `snaphu` MCF, fluent `Graph` API, and CLI.
