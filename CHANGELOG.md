# Changelog

All notable changes to `sarlab` are documented in this file.
This project adheres to [Semantic Versioning](https://semver.org/).

## [0.4.0] - 2026-12-29

### Added
- **Auto-download ESA Precise Orbits (`sarlab.fetch_s1_orbit`)**: cache-first zero-login downloader for Sentinel-1 `AUX_POEORB` / `AUX_RESORB` `.EOF` files from ESA STEP (`step.esa.int`) with NASA ASF fallback (`s1qc.asf.alaska.edu`), month-boundary handling, and `.EOF.zip` extraction. Live-verified on 2026 S1C (`3.68s`, `9,361` OSVs) & S1D (`4.12s`, `9,361` OSVs) with `< 1 ms` cache hits. Wired as `auto_orbit=True` in `tops_interferogram()`, `tops_stack()`, GraphXML (`autoOrbit`), and CLI (`sarlab fetch-orbit`, `--auto-orbit`).
- **Multi-subswath merge (`IW1 + IW2 + IW3` / `"AUTO"`)**: added `discover_s1_subswaths()` and `merge_tops_subswaths()` with coherence-weighted inter-swath circular phase offset alignment and EDT feather blending in complex phasor space. Both `tops_interferogram()` and `tops_stack()` now accept `subswath="IW1,IW2"`, `["IW1", "IW2"]`, or `"AUTO"`/`"ALL"`.
- **Optional CUDA GPU acceleration (`torch.float64`) for Level-1 TOPS**: added `geo_to_radar_cuda()` and `radar_to_geo_cuda()` in `sarlab.gpu` (full `float64` precision for ECEF meters & Unix epoch seconds) with `device="auto"|"cpu"|"cuda"` propagated across `geo_to_radar`, `radar_to_geo`, `resample_tops_burst`, `geocode_tops`, `tops_interferogram`, `tops_stack`, GraphXML, and CLI (`--device`).

## [0.3.0] - 2026-12-29

### Added
- **Native Level-1 Sentinel-1 IW TOPS geometry (`sarlab.tops_geometry`, `sarlab.orbit`)**: clean-room Apache-2.0 `parse_s1_tops_xml()`, `llh_to_ecef()`, `ecef_to_llh()`, `geo_to_radar()`, `radar_to_geo()`, `compute_tops_deramp_phase()`, `deramp_burst()`, `reramp_burst()`, `tops_backgeocode()`, and `interpolate_orbit_hermite_pva()`. Live-verified against all 210 official ESA geolocation grid points on 2026 Sentinel-1C/1D (`0.0005 px` azimuth RMS, `0.0001 px` / `0.2 mm` range RMS).
- **Native Level-1 Sentinel-1 IW TOPS InSAR & geocoding (`sarlab.tops_insar`)**: `open_s1_tops_safe()`, `read_s1_burst()`, `match_tops_bursts()`, `resample_tops_burst()` (Miranda 2017 deramp -> spline resample -> reramp + exact topographic phase removal), `estimate_esd_shift()` (CRLB-weighted 1-D periodogram maximization), `deburst_tops()`, `multilook_complex_interferogram()`, `geocode_tops()`, and `tops_interferogram()`. Live-verified end-to-end on real 2026 Sentinel-1C (`2026-10-24`) + Sentinel-1D (`2026-10-30`) Mount Etna `IW2 VV` SLCs + Copernicus GLO-30 DEM against COMET-LiCSAR `124D_05166_242921`: deramp BW `0.2849 -> 0.1468` (`3.22x` peak), ESD burst-overlap jump reduced `4,931x` (`+1.9725 rad` -> `-0.0004 rad` / `-0.00001 px` = `0.11 mm`), **`circ_corr = 0.9628`**, **`RMSE = 0.2950 rad (1.30 mm)`**, median residual **`0.62 mm`**, coherence **`r = 0.9291`**, and downstream Goldstein -> `snaphu-py-mcf` unwrap (`6s`).
- **One-call multi-date raw `.SAFE.zip` stack runner (`sarlab.tops_stack`)**: single-master coregistration reusing Range-Doppler-DEM geometry across all secondary acquisitions, automatic SBAS pair network, triangle loop-closure QA, coherence-weighted SBAS/NSBAS inversion, optional spatiotemporal APS filtering, and HDF5 / GeoTIFF / PS GeoJSON export.
- **Graph & CLI integration**: added `S1-TOPS-Interferogram` and `S1-TOPS-Stack` Graph operators (25 total) and `sarlab tops-ifg` / `sarlab tops-stack` CLI subcommands.

### Fixed
- Resolved `affine 2.4.0` vs. `3.0.1` operator compatibility (`@` / `*`) across `types.py`, `insar.py`, `sar.py`, and `io.py`, and removed ElementTree truth-value deprecation warnings in `graph.py`.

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
