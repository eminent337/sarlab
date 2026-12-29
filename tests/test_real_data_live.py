"""Opt-in live real-satellite validation tests for sarlab.

Run zero-login public ESA / COMET-LiCSAR validation:
    SARLAB_RUN_LIVE=1 pytest -v tests/test_real_data_live.py

Run full raw Level-1 Sentinel-1 .SAFE / .SAFE.zip validation (optional):
    SARLAB_RUN_LIVE=1 SARLAB_LIVE_SAFE_DIR=/path/to/safes pytest -v tests/test_real_data_live.py
"""

from __future__ import annotations

import math
import os
import time
from pathlib import Path

import numpy as np
import pytest

import sarlab
from sarlab.tops_geometry import S1BurstInfo, S1TopsSwath, _sample_dem_llh

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(
        os.environ.get("SARLAB_RUN_LIVE", "").strip().lower() not in {"1", "true", "yes"},
        reason="Set SARLAB_RUN_LIVE=1 to run live real-satellite validation tests",
    ),
]

LICSAR_ETNA_BASE = (
    "https://gws-access.jasmin.ac.uk/public/nceo_geohazards/"
    "LiCSAR_products.public/124/124D_05166_242921/interferograms"
)
LICSAR_ETNA_DEM_URL = (
    "https://gws-access.jasmin.ac.uk/public/nceo_geohazards/"
    "LiCSAR_products/124/124D_05166_242921/metadata/124D_05166_242921.geo.hgt.tif"
)
ETNA_BOUNDS = (14.75, 37.55, 15.25, 37.95)
RAD_TO_MM = (sarlab.SENTINEL1_WAVELENGTH_M * 1000.0) / (4.0 * np.pi)


def test_live_esa_poeorb_fetch_and_hermite() -> None:
    """Zero-login fetch of real ESA AUX_POEORB orbits, cache check, and Hermite interpolation."""
    targets = [
        ("S1C", "2026-10-24T05:04:00Z"),
        ("S1D", "2026-10-30T05:04:00Z"),
    ]
    for mission, utc_iso in targets:
        path = sarlab.fetch_s1_orbit(mission, utc_iso)
        assert path.exists()
        assert "AUX_POEORB" in path.name

        t0 = time.perf_counter()
        cached_path = sarlab.fetch_s1_orbit(mission, utc_iso)
        cache_dt = time.perf_counter() - t0
        assert cached_path == path
        assert cache_dt < 0.1

        track = sarlab.parse_poeorb_eof(path)
        assert len(track.vectors) >= 9000

        mid_ts = float(np.median(track.times_s))
        pos, vel = sarlab.interpolate_orbit_hermite(track, np.array([mid_ts]))
        r_m = float(np.linalg.norm(pos[0]))
        v_m_s = float(np.linalg.norm(vel[0]))
        assert 6.9e6 < r_m < 7.2e6
        assert 7300.0 < v_m_s < 7700.0


def test_live_comet_licsar_etna_filter_unwrap_and_rmse() -> None:
    """Zero-login Mount Etna 2018 eruption wrapped phase -> Goldstein -> unwrap vs COMET-LiCSAR."""
    pair = "20181222_20181228"
    ifg = sarlab.read_interferogram(
        f"{LICSAR_ETNA_BASE}/{pair}/{pair}.geo.diff_unfiltered_pha.tif",
        f"{LICSAR_ETNA_BASE}/{pair}/{pair}.geo.cc.tif",
        bounds=ETNA_BOUNDS,
        zero_is_nodata=True,
    )
    lics_unw = sarlab.read(
        f"{LICSAR_ETNA_BASE}/{pair}/{pair}.geo.unw.tif",
        bounds=ETNA_BOUNDS,
        zero_is_nodata=True,
    )
    assert ifg.metadata["coherence_scaled_from_uint8"] is True

    res_before = sum(sarlab.count_phase_residues(ifg.array))
    filt = sarlab.goldstein_filter(ifg, alpha=0.75, adaptive=True, fft_size=64, device="auto")
    res_after = sum(sarlab.count_phase_residues(filt.array))
    assert res_after < res_before * 0.70

    unw = sarlab.phase_unwrap(
        filt,
        mode="auto",
        coherence_threshold=0.35,
        mask_low_coherence=True,
        output_units="rad",
    )
    both = np.isfinite(unw.array) & np.isfinite(lics_unw.array) & (ifg.coherence >= 0.45)
    assert int(both.sum()) > 50_000

    diff = unw.array[both] - lics_unw.array[both]
    err = diff - np.median(diff)
    rmse_rad = float(np.sqrt(np.mean(err ** 2)))
    rmse_mm = rmse_rad * RAD_TO_MM
    corr = float(np.corrcoef(unw.array[both], lics_unw.array[both])[0, 1])

    if unw.metadata.get("engine") == "snaphu-py-mcf":
        assert corr > 0.99
        assert rmse_mm < 1.5
    else:
        assert corr > 0.98
        assert rmse_mm < 2.0
        assert rmse_rad < 0.45


def test_live_comet_licsar_closed_triangle_and_doin_dem() -> None:
    """Zero-login Mount Etna 2026 closed triangle loop closure QA and real DEM Doin correction."""
    pairs = ("20261018_20261024", "20261024_20261030", "20261018_20261030")
    p12, p23, p13 = [
        sarlab.read(
            f"{LICSAR_ETNA_BASE}/{pair}/{pair}.geo.unw.tif",
            bounds=ETNA_BOUNDS,
            zero_is_nodata=True,
        )
        for pair in pairs
    ]
    dem = sarlab.read(LICSAR_ETNA_DEM_URL, bounds=ETNA_BOUNDS, zero_is_nodata=True)

    lc = sarlab.loop_closure_check(p12, p23, p13, remove_offset=True)
    assert lc.metadata["passed"] is True
    assert float(lc.metadata["rms_closure_rad"]) < 0.5

    atmo = sarlab.atmospheric_correction(p23, dem=dem, method="doin_elevation")
    assert atmo.metadata["used_dem"] is True
    assert float(atmo.metadata["std_after"]) < float(atmo.metadata["std_before"])


def test_live_real_etna_dem_steep_slope_radar_to_geo_accuracy() -> None:
    """Zero-login real ESA S1C AUX_POEORB + real Mount Etna DEM steep-slope convergence test."""
    from datetime import datetime, timezone

    orbit_path = sarlab.fetch_s1_orbit("S1C", "2026-10-24T05:04:00Z")
    track = sarlab.parse_poeorb_eof(orbit_path)
    dem = sarlab.read(LICSAR_ETNA_DEM_URL, bounds=(14.88, 37.65, 15.12, 37.85), zero_is_nodata=True)

    # Sample 2,500 real finite DEM points across Mount Etna's steep flanks
    h_arr = np.asarray(dem.array, dtype=np.float64)
    a, b, c, d, e, f = (float(v) for v in dem.transform)
    rows, cols = np.nonzero(np.isfinite(h_arr))
    assert rows.size >= 2500
    rng = np.random.default_rng(42)
    pick = rng.choice(rows.size, size=2500, replace=False)
    rr, cc = rows[pick], cols[pick]
    # Note: RasterProduct.transform is stored as GDAL (x0, dx, rot1, y0, rot2, dy)
    lon_pts = a + (cc + 0.5) * b + (rr + 0.5) * c
    lat_pts = d + (cc + 0.5) * e + (rr + 0.5) * f
    h_pts = h_arr[rr, cc]
    p_tgt = sarlab.llh_to_ecef(lon_pts, lat_pts, h_pts)

    # Anchor a realistic S1 IW swath timing window to the real S1C AUX_POEORB pass over Etna
    nominal_ts = datetime(2026, 10, 24, 5, 4, 0, tzinfo=timezone.utc).timestamp()
    t_grid = np.linspace(nominal_ts - 120.0, nominal_ts + 120.0, 241)
    pos_g, vel_g = sarlab.interpolate_orbit_hermite(track, t_grid)
    etna_ecef = sarlab.llh_to_ecef(14.999, 37.751, float(np.nanmax(h_pts)))
    doppler = np.sum((pos_g - etna_ecef[None, :]) * vel_g, axis=1)
    t_center = float(t_grid[int(np.argmin(np.abs(doppler)))])

    # Refine exact zero-Doppler center for Etna summit via 5 Newton steps
    for _ in range(5):
        p_c, v_c, a_c = sarlab.interpolate_orbit_hermite_pva(track, np.array([t_center]))
        diff_c = p_c[0] - etna_ecef
        t_center -= float(np.dot(diff_c, v_c[0]) / (np.dot(v_c[0], v_c[0]) + np.dot(diff_c, a_c[0])))

    p_c, _ = sarlab.interpolate_orbit_hermite(track, np.array([t_center]))
    sr_est = np.linalg.norm(p_c[0] - p_tgt, axis=1)
    slant_t0 = float(2.0 * (np.min(sr_est) - 5000.0) / sarlab.SPEED_OF_LIGHT_M_S)
    az_dt = 0.002055556299999998
    rg_fs = 64345238.12571428
    n_lines = 4000
    n_samples = int(math.ceil((2.0 * (np.max(sr_est) - np.min(sr_est) + 10000.0) / sarlab.SPEED_OF_LIGHT_M_S) * rg_fs))

    burst0 = S1BurstInfo(
        index=0,
        burst_id=0,
        azimuth_time_utc="2026-10-24T05:04:00+00:00",
        azimuth_time_s=t_center - 0.5 * n_lines * az_dt,
        sensing_time_s=t_center - 0.5 * n_lines * az_dt,
        byte_offset=0,
        lines_per_burst=n_lines,
        samples_per_burst=n_samples,
        first_valid_sample=np.zeros(n_lines, dtype=np.int32),
        last_valid_sample=np.full(n_lines, n_samples - 1, dtype=np.int32),
    )
    swath = S1TopsSwath(
        mission="S1C",
        pass_direction="DESCENDING",
        subswath="IW2",
        polarization="VV",
        radar_frequency_hz=5405000454.33435,
        wavelength_m=sarlab.SENTINEL1_WAVELENGTH_M,
        azimuth_steering_rate_deg_s=1.590368784,
        azimuth_time_interval_s=az_dt,
        range_sampling_rate_hz=rg_fs,
        range_pixel_spacing_m=2.329562114715323,
        slant_range_time_s=slant_t0,
        lines_per_burst=n_lines,
        samples_per_burst=n_samples,
        number_of_lines=n_lines,
        number_of_samples=n_samples,
        bursts=[burst0],
        dc_estimates=[],
        fm_rates=[],
        orbit=track,
        gcp_grid=[],
    )

    rad = sarlab.geo_to_radar(swath, lon_pts, lat_pts, h_pts, burst_idx=0, device="cpu")
    geo_np = sarlab.radar_to_geo(
        swath,
        0,
        rad["line_in_burst"],
        rad["sample"],
        dem=dem,
        tol_m=1e-4,
        max_iter=60,
        device="cpu",
    )
    h_dem_np = _sample_dem_llh(dem, geo_np["lon_deg"], geo_np["lat_deg"])
    err_np = np.abs(geo_np["height_m"] - h_dem_np)
    assert int(np.sum(err_np > 1e-3)) == 0
    assert float(np.max(err_np)) < 1e-3

    rad_rt = sarlab.geo_to_radar(
        swath,
        geo_np["lon_deg"],
        geo_np["lat_deg"],
        geo_np["height_m"],
        burst_idx=0,
        device="cpu",
    )
    assert float(np.max(np.abs(rad_rt["azimuth_time_s"] - rad["azimuth_time_s"]))) < 1e-6

    try:
        import torch  # noqa: F401
    except ImportError:
        return

    from rasterio.transform import Affine
    from sarlab.gpu import radar_to_geo_cuda

    eta_f = burst0.azimuth_time_s + rad["line_in_burst"] * swath.azimuth_time_interval_s
    sr_all = 0.5 * sarlab.SPEED_OF_LIGHT_M_S * (swath.slant_range_time_s + rad["sample"] / swath.range_sampling_rate_hz)
    pos_u, vel_u = sarlab.interpolate_orbit_hermite(track, eta_f)
    v_hat = vel_u / np.linalg.norm(vel_u, axis=1, keepdims=True)
    n_hat = -pos_u / np.linalg.norm(pos_u, axis=1, keepdims=True)
    n_perp = n_hat - np.sum(n_hat * v_hat, axis=1, keepdims=True) * v_hat
    n_perp /= np.linalg.norm(n_perp, axis=1, keepdims=True)
    c_perp = np.cross(n_perp, v_hat)
    inv = ~Affine.from_gdal(*dem.transform)
    inv_t = (float(inv.a), float(inv.b), float(inv.c), float(inv.d), float(inv.e), float(inv.f))

    lon_pt, lat_pt, h_pt, _xyz_pt = radar_to_geo_cuda(
        pos_u,
        n_perp,
        c_perp,
        np.arange(lon_pts.size, dtype=np.int64),
        sr_all,
        h_arr,
        inv_t,
        re_init=6371000.0,
        default_h=0.0,
        geoid_offset_m=0.0,
        max_iter=60,
        tol_m=1e-4,
        torch_device="cpu",
    )
    h_dem_pt = _sample_dem_llh(dem, lon_pt, lat_pt)
    assert float(np.max(np.abs(h_pt - h_dem_pt))) < 1e-3
    assert float(np.max(np.abs(h_pt - geo_np["height_m"]))) < 1e-3
    assert float(np.max(np.abs(lon_pt - geo_np["lon_deg"]))) < 1e-6
    assert float(np.max(np.abs(lat_pt - geo_np["lat_deg"]))) < 1e-6


def test_live_raw_s1_tops_interferogram_and_stack() -> None:
    """Optional raw Level-1 Sentinel-1 .SAFE / .SAFE.zip end-to-end validation."""
    safe_dir_env = os.environ.get("SARLAB_LIVE_SAFE_DIR", "").strip()
    if not safe_dir_env:
        pytest.skip("Set SARLAB_LIVE_SAFE_DIR to a directory with >= 2 Sentinel-1 .SAFE(.zip) scenes")

    safe_dir = Path(safe_dir_env).expanduser()
    if not safe_dir.is_dir():
        pytest.skip(f"SARLAB_LIVE_SAFE_DIR does not exist: {safe_dir}")

    scenes = sorted(
        p for p in safe_dir.iterdir()
        if p.name.endswith(".SAFE") or p.name.endswith(".SAFE.zip")
    )
    if len(scenes) < 2:
        pytest.skip(f"Expected >= 2 Sentinel-1 .SAFE(.zip) scenes in {safe_dir}, found {len(scenes)}")

    dem_env = os.environ.get("SARLAB_LIVE_DEM", "").strip()
    dem = sarlab.read(dem_env) if dem_env else sarlab.read(LICSAR_ETNA_DEM_URL, bounds=ETNA_BOUNDS, zero_is_nodata=True)

    ifg = sarlab.tops_interferogram(
        scenes[0],
        scenes[1],
        dem=dem,
        subswath="AUTO",
        auto_orbit=True,
        device="auto",
    )
    finite_phase = ifg.array[np.isfinite(ifg.array)]
    assert finite_phase.size > 0
    assert float(np.min(finite_phase)) >= -np.pi - 1e-6
    assert float(np.max(finite_phase)) <= np.pi + 1e-6
    if ifg.coherence is not None:
        finite_coh = ifg.coherence[np.isfinite(ifg.coherence)]
        assert finite_coh.size > 0
        assert float(np.min(finite_coh)) >= -1e-6
        assert float(np.max(finite_coh)) <= 1.0 + 1e-6

    if len(scenes) >= 3:
        ts = sarlab.tops_stack(
            scenes[:3],
            dem=dem,
            subswath="AUTO",
            auto_orbit=True,
            max_neighbors=2,
            device="auto",
        )
        assert ts.metadata.get("mean_temporal_coherence", 0.0) > 0.5
