# `sarlab`

Zero-SNAP, zero-Java native Python **SAR & InSAR** processing engine engineered for reproducible geodetic monitoring, mining/infrastructure subsidence, volcano/earthquake response, and GPU-accelerated pipelines.

## Scope & Ecosystem Position

`sarlab` excels as a lightweight, cloud-native **InSAR time-series, filtering, unwrapping, QA, and multi-mission reader engine** compatible with:
- **COMET-LiCSAR** wrapped & unwrapped GeoTIFFs (HTTP range-request windowing)
- **NASA NISAR L2** HDF5 (`LSAR`/`SSAR`: **`GUNW`** with `ionospherePhaseScreen` subtraction, **`GCOV`** backscatter covariance, and **`GSLC`** complex geocoded SLCs, deriving exact wavelength from `centerFrequency`)
- **NASA OPERA DISP-S1** NetCDF-4 (`displacement`, `temporal_coherence`)
- **NASA/JPL ARIA S1 GUNW** NetCDF-4 (`/science/grids/data/unwrappedPhase`)
- **MintPy** HDF5 archives (`velocity.h5`, `timeseries.h5`, `temporalCoherence.h5`)
- **Pre-coregistered Sentinel-1 / ALOS / TerraSAR-X** complex SLC GeoTIFFs

For raw Level-1 Sentinel-1 IW TOPS burst ESD coregistration, pair `sarlab` with upstream tools (`sarlab[tops]`, ISCE3, PyGMTSAR, HyP3, or COMET-LiCSAR).
