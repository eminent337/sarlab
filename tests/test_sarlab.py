"""Standalone accuracy benchmark & integration tests for sarlab."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from scipy import ndimage

import sarlab as sar


def _write_tif(path: Path, arr: np.ndarray, crs: str = "EPSG:4326") -> Path:
    tf = from_origin(-0.1, 5.7, 0.001, 0.001)
    is_c = np.iscomplexobj(arr)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=arr.shape[0],
        width=arr.shape[1],
        count=1,
        dtype="complex64" if is_c else "float32",
        crs=crs,
        transform=tf,
    ) as dst:
        dst.write(arr.astype(np.complex64 if is_c else np.float32), 1)
    return path


def _make_circular_orbit_eof(t_step_s: float = 10.0, count: int = 12) -> tuple[bytes, float, float, float]:
    """Generate a realistic Sentinel-1 circular LEO orbit arc (~7071 km radius, ~7.5 km/s)."""
    radius = 7071000.0
    omega = 7500.0 / radius  # rad/s
    t0 = datetime(2025, 1, 1, 6, 0, 0, tzinfo=timezone.utc)
    osvs = []
    for i in range(count):
        dt_s = i * t_step_s
        utc = (t0 + timedelta(seconds=dt_s)).strftime("UTC=%Y-%m-%dT%H:%M:%S.%f")
        ang = omega * dt_s
        x = radius * math.cos(ang)
        y = radius * math.sin(ang)
        z = 0.0
        vx = -radius * omega * math.sin(ang)
        vy = radius * omega * math.cos(ang)
        vz = 0.0
        osvs.append(
            f"<OSV><UTC>{utc}</UTC><X>{x:.6f}</X><Y>{y:.6f}</Y><Z>{z:.6f}</Z>"
            f"<VX>{vx:.6f}</VX><VY>{vy:.6f}</VY><VZ>{vz:.6f}</VZ></OSV>"
        )
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        "<Earth_Explorer_File><Earth_Explorer_Header><Fixed_Header><Mission>Sentinel-1A</Mission>"
        "</Fixed_Header></Earth_Explorer_Header><Data_Block><List_of_OSVs>"
        + "".join(osvs)
        + "</List_of_OSVs></Data_Block></Earth_Explorer_File>"
    )
    return xml.encode("utf-8"), radius, omega, t0.timestamp()


def test_poeorb_hermite_interpolation_mm_accuracy() -> None:
    eof_bytes, radius, omega, t0_s = _make_circular_orbit_eof(t_step_s=10.0, count=12)
    track = sar.parse_poeorb_eof(eof_bytes)
    assert track.mission == "Sentinel-1A"
    assert len(track.vectors) == 12

    # Query exact midpoints between 10 s OSVs (+5 s, +15 s, ..., +95 s)
    offsets = np.arange(5.0, 100.0, 10.0)
    pos, vel = sar.interpolate_orbit_hermite(track, t0_s + offsets)
    true_ang = omega * offsets
    true_pos = np.column_stack([radius * np.cos(true_ang), radius * np.sin(true_ang), np.zeros_like(true_ang)])
    true_vel = np.column_stack([-radius * omega * np.sin(true_ang), radius * omega * np.cos(true_ang), np.zeros_like(true_ang)])

    pos_err_m = float(np.max(np.linalg.norm(pos - true_pos, axis=1)))
    vel_err_m_s = float(np.max(np.linalg.norm(vel - true_vel, axis=1)))
    assert pos_err_m < 0.005, f"Hermite midpoint position error too high: {pos_err_m} m"
    assert vel_err_m_s < 0.001, f"Hermite midpoint velocity error too high: {vel_err_m_s} m/s"

    # Perpendicular baseline verification
    ref_pos = np.array([7071000.0, 0.0, 0.0])
    ref_vel = np.array([0.0, 7500.0, 0.0])
    target = np.array([6371000.0, 0.0, 0.0])  # straight nadir
    sec_pos = np.array([7071000.0, 0.0, 125.0])  # pure cross-track 125 m
    b_perp = sar.compute_perpendicular_baseline(ref_pos, ref_vel, sec_pos, target)
    assert abs(abs(b_perp) - 125.0) < 1e-6


def test_snaphu_mcf_and_weighted_pcg_unwrapping() -> None:
    yy, xx = np.mgrid[0:64, 0:64]
    true_phase = -5.5 * np.exp(-(((xx - 32) ** 2 + (yy - 32) ** 2) / (2 * 10.0 ** 2)))
    wrapped = np.angle(np.exp(1j * true_phase))
    coh = np.full((64, 64), 0.92, dtype=np.float64)
    ifg = sar.RasterProduct(array=wrapped, coherence=coh, units="rad")

    # Test built-in Weighted-PCG congruence
    unw_pcg = sar.phase_unwrap(ifg, mode="Weighted-PCG", congruence=True, output_units="rad")
    assert unw_pcg.metadata["engine"] == "sarlab-weighted-pcg"
    rewrap_diff = np.abs(np.angle(np.exp(1j * (unw_pcg.array - wrapped))))
    assert float(np.nanmax(rewrap_diff)) < 1e-4

    # Test real pure-C Stanford SNAPHU MCF when installed
    if sar.probe_tops_backends()["snaphu"]:
        unw_mcf = sar.phase_unwrap(ifg, mode="snaphu", output_units="rad")
        assert unw_mcf.metadata["engine"] == "snaphu-py-mcf"
        # Compare shape after removing arbitrary constant cycle offset
        diff = (unw_mcf.array - np.nanmedian(unw_mcf.array)) - (true_phase - np.nanmedian(true_phase))
        assert float(np.nanmax(np.abs(diff))) < 0.05


def test_fluent_graph_xml_roundtrip_and_execution(tmp_path: Path) -> None:
    yy, xx = np.mgrid[0:48, 0:48]
    def_phase = -3.8 * np.exp(-(((xx - 24) ** 2 + (yy - 24) ** 2) / (2 * 8.0 ** 2)))
    rng = np.random.default_rng(1)
    phi1 = rng.uniform(-np.pi, np.pi, (48, 48))
    phi2 = phi1 - def_phase
    s1 = _write_tif(tmp_path / "s1.tif", 2.0 * np.exp(1j * phi1))
    s2 = _write_tif(tmp_path / "s2.tif", 2.0 * np.exp(1j * phi2))

    g = (
        sar.Graph("fluent_slc")
        .add("r1", "Read", scenePath=str(s1))
        .add("r2", "Read", scenePath=str(s2))
        .add("ifg", "Interferogram", sources=["r1", "r2"], coherenceWindow=5)
        .add("filt", "GoldsteinFilter", sources=["ifg"], alpha=0.75, adaptive=True, fftSize=32)
        .add("unw", "Phase-Unwrap", sources=["filt"], mode="auto", outputUnits="mm")
        .add("w", "Write", sources=["unw"], fileName="deform_mm")
    )
    assert g.validate() == []
    xml = g.to_xml()
    g2 = sar.Graph.from_xml(xml)
    res = g2.run(output_dir=tmp_path / "out")
    assert res["status"] == "success"
    assert len(res["outputs"]) == 1
    out_tif = Path(res["outputs"][0]["path"])
    assert out_tif.is_file()
    with rasterio.open(out_tif) as src:
        arr = src.read(1)
        assert arr.shape == (48, 48)
        assert float(np.nanmax(arr) - np.nanmin(arr)) > 5.0


def test_full_sar_and_insar_functional_api(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    yy, xx = np.mgrid[0:64, 0:64]

    # Calibration + Speckle + Flood + DualPol
    clean = np.full((64, 64), 0.12, dtype=np.float64)
    clean[20:44, 20:44] = 0.004
    noisy = np.maximum(clean * rng.gamma(4.0, 0.25, clean.shape), 1e-4)
    raw = sar.RasterProduct(array=noisy, transform=(-0.1, 0.001, 0.0, 5.7, 0.0, -0.001))
    cal = sar.calibrate(raw, to_db=True)
    spk = sar.speckle_filter(cal, window_size=5)
    assert spk.metadata["variance_after"] < spk.metadata["variance_before"]
    fld = sar.flood_detect(raw, method="otsu", min_size_px=8)
    assert fld.feature_count >= 1
    rvi = sar.dualpol_indices(raw, raw)
    assert float(np.nanmean(rvi.array)) == pytest.approx(2.0, abs=1e-4)

    # Coregister sub-pixel shift
    ref_img = np.exp(-(((xx - 22) ** 2 + (yy - 26) ** 2) / 50.0)) + 0.3 * ndimage.gaussian_filter(rng.normal(size=(64, 64)), 1.5)
    sec_img = ndimage.shift(ref_img, shift=(2.5, -3.25), order=3, mode="wrap")
    cg = sar.coregister(sar.RasterProduct(array=ref_img), sar.RasterProduct(array=sec_img))
    assert cg.metadata["dy_px"] == pytest.approx(-2.5, abs=0.35)
    assert cg.metadata["dx_px"] == pytest.approx(3.25, abs=0.35)

    # CCD
    ccd = sar.ccd_detect(sar.RasterProduct(array=ref_img), sar.RasterProduct(array=ref_img.copy()), gamma_threshold=0.5)
    assert ccd.feature_count == 0

    # Loop Closure QA
    p12 = sar.RasterProduct(array=np.full((32, 32), 1.0), units="rad")
    p23 = sar.RasterProduct(array=np.full((32, 32), -0.4), units="rad")
    p13 = sar.RasterProduct(array=np.full((32, 32), 0.6), units="rad")
    p13_bad = np.full((32, 32), 0.6)
    p13_bad[8:24, 8:24] += 2.0 * np.pi
    assert sar.loop_closure_check(p12, p23, p13).metadata["passed"] is True
    lc_bad = sar.loop_closure_check(p12, p23, sar.RasterProduct(array=p13_bad, units="rad"))
    assert lc_bad.metadata["nonzero_ambiguity_pixels"] == 256
    assert lc_bad.metadata["passed"] is False

    # Atmospheric (Doin phase-elevation + ramp)
    def_sig = -1.5 * np.exp(-(((xx - 32) ** 2 + (yy - 32) ** 2) / 72.0))
    dem_arr = 800.0 * np.exp(-(((xx - 16) ** 2 + (yy - 48) ** 2) / 392.0)) + 0.5 * xx
    obs = def_sig + 0.015 * dem_arr + 0.04 * (xx - 32)
    ac = sar.atmospheric_correction(sar.RasterProduct(array=obs), dem=sar.RasterProduct(array=dem_arr), corr_threshold=0.2)
    assert ac.metadata["used_dem"] is True

    # SBAS SVD inversion
    wl_mm = sar.SENTINEL1_WAVELENGTH_M * 1000.0
    dt_yr = 12.0 / 365.25
    sc = (4.0 * np.pi) / wl_mm
    sbas = sar.sbas_invert(
        [
            sar.RasterProduct(array=np.full((12, 12), -36.5 * dt_yr * sc), units="rad"),
            sar.RasterProduct(array=np.full((12, 12), -36.5 * dt_yr * sc), units="rad"),
            sar.RasterProduct(array=np.full((12, 12), -36.5 * 2 * dt_yr * sc), units="rad"),
        ],
        date_pairs=[(0, 1), (1, 2), (0, 2)],
        dt_days=12.0,
    )
    assert sbas.metadata["mean_temporal_coherence"] > 0.99
    assert float(np.nanmean(sbas.array)) == pytest.approx(-36.5, abs=0.1)

    # LOS decomposition
    ea, _, ua = sar.S1_ASCENDING.unit_vector()
    ed, _, ud = sar.S1_DESCENDING.unit_vector()
    asc = sar.RasterProduct(array=np.full((12, 12), ua * -30.0 + ea * 12.0), units="mm/yr")
    desc = sar.RasterProduct(array=np.full((12, 12), ud * -30.0 + ed * 12.0), units="mm/yr")
    vert = sar.los_decompose(asc, desc, output_component="vertical")
    east = sar.los_decompose(asc, desc, output_component="east")
    assert float(np.nanmean(vert.array)) == pytest.approx(-30.0, abs=0.05)
    assert float(np.nanmean(east.array)) == pytest.approx(12.0, abs=0.05)

    # PS extraction UNIT-aware m/yr -> mm/yr
    ps_prod = sar.RasterProduct(
        array=np.full((8, 8), -0.025),
        coherence=np.full((8, 8), 0.9),
        units="m/year",
        metadata={"unit_attr": "m/year"},
    )
    ps = sar.ps_extract(ps_prod, coherence_threshold=0.7)
    assert ps.feature_count == 64
    assert ps.geojson["features"][0]["properties"]["velocity_mm_yr"] == pytest.approx(-25.0, abs=1e-2)


def test_cli_info_and_orbit_info(tmp_path: Path) -> None:
    res = subprocess.run(
        [sys.executable, "-m", "sarlab.cli", "info"],
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(res.stdout)
    assert data["engine"] == "sarlab"
    assert data["snap_required"] is False
    assert "gpu" in data
    assert len(data["operators"]) == 23

    eof_bytes, *_ = _make_circular_orbit_eof()
    eof_path = tmp_path / "test_poeorb.EOF"
    eof_path.write_bytes(eof_bytes)
    orb_res = subprocess.run(
        [sys.executable, "-m", "sarlab.cli", "orbit-info", str(eof_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    orb = json.loads(orb_res.stdout)
    assert orb["mission"] == "Sentinel-1A"
    assert orb["osv_count"] == 12


def test_hdf5_companion_coherence_loaded_and_preserved_across_subset_and_interferogram(tmp_path: Path) -> None:
    import h5py

    h, w = 40, 60
    yy, xx = np.mgrid[0:h, 0:w]
    vel = -0.01 + 0.0002 * xx  # m/yr
    coh = np.clip(0.2 + 0.75 * (yy / (h - 1)), 0.0, 1.0)

    vel_path = tmp_path / "velocity.h5"
    coh_path = tmp_path / "temporalCoherence.h5"
    with h5py.File(vel_path, "w") as hf:
        ds = hf.create_dataset("velocity", data=vel.astype(np.float32))
        ds.attrs["UNIT"] = "m/year"
        hf.attrs["X_FIRST"] = 14.0
        hf.attrs["X_STEP"] = 0.001
        hf.attrs["Y_FIRST"] = 38.0
        hf.attrs["Y_STEP"] = -0.001
    with h5py.File(coh_path, "w") as hf:
        hf.create_dataset("temporalCoherence", data=coh.astype(np.float32))

    loaded = sar.read(vel_path)
    assert loaded.coherence is not None
    assert loaded.coherence.shape == (h, w)
    assert loaded.metadata["coherence_source"] == str(coh_path)
    assert float(np.nanmin(loaded.coherence)) == pytest.approx(0.2, abs=1e-4)
    assert float(np.nanmax(loaded.coherence)) == pytest.approx(0.95, abs=1e-4)

    sub = sar.subset(loaded, window=(10, 10, 30, 20))
    assert sub.coherence is not None
    assert sub.coherence.shape == (20, 30)
    assert float(np.nanmean(sub.coherence)) == pytest.approx(float(np.nanmean(coh[10:30, 10:40])), abs=1e-4)

    ifg = sar.interferogram(sub)
    assert ifg.metadata["mode"] == "single_raster_rewrap"
    assert ifg.metadata["coherence_source"] == "upstream_product"
    assert ifg.coherence is not None
    assert float(np.nanmean(ifg.coherence)) == pytest.approx(float(np.nanmean(sub.coherence)), abs=1e-4)


def test_ps_extract_2d_stratified_no_diagonal_striping_and_prefers_high_coherence() -> None:
    h, w = 140, 180
    yy, xx = np.mgrid[0:h, 0:w]
    vel = 12.0 + 0.01 * xx - 0.005 * yy

    # Case 1: Uniform coherence -> clean 2D stratified grid covering all 4 quadrants
    prod_uniform = sar.RasterProduct(
        array=vel,
        coherence=np.ones((h, w), dtype=np.float64),
        transform=(14.0, 0.001, 0.0, 38.0, 0.0, -0.001),
        units="mm/yr",
    )
    ps_u = sar.ps_extract(prod_uniform, coherence_threshold=0.7, max_points=200)
    assert 170 <= ps_u.feature_count <= 200
    assert ps_u.metadata["sampling_method"] == "2d_stratified_grid"
    assert ps_u.metadata["coherence_is_uniform"] is True
    assert ps_u.metadata["candidates_passing_threshold"] == h * w
    rows_u = [f["properties"]["row"] for f in ps_u.geojson["features"]]
    cols_u = [f["properties"]["col"] for f in ps_u.geojson["features"]]
    assert len(set(rows_u)) >= 10
    assert len(set(cols_u)) >= 10
    # Confirm coverage across all 4 quadrants
    assert any(r < h // 2 and c < w // 2 for r, c in zip(rows_u, cols_u))
    assert any(r < h // 2 and c >= w // 2 for r, c in zip(rows_u, cols_u))
    assert any(r >= h // 2 and c < w // 2 for r, c in zip(rows_u, cols_u))
    assert any(r >= h // 2 and c >= w // 2 for r, c in zip(rows_u, cols_u))

    # Case 2: Varying coherence -> prefers high coherence pixels inside each 2D cell
    coh = np.full((h, w), 0.72, dtype=np.float64)
    coh[::10, ::10] = 0.99
    prod_var = sar.RasterProduct(
        array=vel,
        coherence=coh,
        transform=(14.0, 0.001, 0.0, 38.0, 0.0, -0.001),
        units="mm/yr",
    )
    ps_v = sar.ps_extract(prod_var, coherence_threshold=0.7, max_points=100)
    assert ps_v.metadata["sampling_method"] == "2d_stratified_coherence"
    assert ps_v.metadata["coherence_is_uniform"] is False
    assert ps_v.metadata["stats"]["coherence_mean"] > 0.95
    assert "velocity_min_mm_yr" in ps_v.metadata["stats"]


def test_ps_extract_converts_radians_over_stale_unit_attr_and_warns_on_wrapped() -> None:
    expected_mm = 2.9267 * (sar.SENTINEL1_WAVELENGTH_M * 1000.0) / (4.0 * math.pi)
    wrapped_prod = sar.RasterProduct(
        array=np.full((12, 12), 2.9267, dtype=np.float64),
        coherence=np.ones((12, 12), dtype=np.float64),
        units="rad",
        metadata={"unit_attr": "mm/yr", "engine": "sarlab-baran-goldstein"},
    )
    ps_w = sar.ps_extract(wrapped_prod, coherence_threshold=0.7)
    assert ps_w.feature_count == 144
    assert ps_w.geojson["features"][0]["properties"]["velocity_mm_yr"] == pytest.approx(expected_mm, abs=1e-2)
    assert ps_w.metadata["converted_from_units"] == "rad"
    assert ps_w.metadata["wrapped_phase_warning"] is True
    assert "warning" in ps_w.metadata

    unwrapped_prod = sar.RasterProduct(
        array=np.full((12, 12), 12.918, dtype=np.float64),
        coherence=np.ones((12, 12), dtype=np.float64),
        units="mm",
        metadata={"unit_attr": "mm/yr", "engine": "snaphu-py-mcf"},
    )
    ps_u = sar.ps_extract(unwrapped_prod, coherence_threshold=0.7)
    assert ps_u.geojson["features"][0]["properties"]["velocity_mm_yr"] == pytest.approx(12.918, abs=1e-3)
    assert ps_u.metadata["wrapped_phase_warning"] is False
    assert "converted_from_units" not in ps_u.metadata


def test_atmospheric_correction_preserves_inverted_velocity_unless_forced() -> None:
    yy, xx = np.mgrid[0:24, 0:24]
    vel = 12.0 + 0.05 * xx - 0.02 * yy
    prod = sar.RasterProduct(
        array=vel,
        units="mm",
        metadata={"dataset": "velocity", "unit_attr": "mm/yr"},
    )
    skipped = sar.atmospheric_correction(prod, method="auto")
    assert skipped.metadata["method_applied"] == "skipped_inverted_velocity"
    assert skipped.metadata["is_detrended_residual"] is False
    assert float(np.nanmean(skipped.array)) == pytest.approx(float(np.nanmean(vel)), abs=1e-5)

    forced = sar.atmospheric_correction(prod, method="auto", force=True)
    assert forced.metadata["method_applied"] == "linear_ramp"
    assert forced.metadata["is_detrended_residual"] is True
    assert abs(float(np.nanmean(forced.array))) < 1e-4

    explicit = sar.atmospheric_correction(prod, method="linear_ramp")
    assert explicit.metadata["method_applied"] == "linear_ramp"
    assert explicit.metadata["is_detrended_residual"] is True


def test_read_interferogram_uint8_coherence_zero_nodata_and_bounds(tmp_path: Path) -> None:
    h, w = 40, 40
    yy, xx = np.mgrid[0:h, 0:w]
    phase = np.angle(np.exp(1j * (0.25 * xx - 0.15 * yy))).astype(np.float32)
    phase[:6, :] = 0.0  # LiCSAR ocean/border convention (nodata=None, zero=masked)
    coh_u8 = np.clip(np.round((0.35 + 0.55 * (yy / (h - 1))) * 255.0), 0, 255).astype(np.uint8)

    tf = from_origin(14.0, 38.0, 0.01, 0.01)
    pha_path = tmp_path / "pair.geo.diff_unfiltered_pha.tif"
    coh_path = tmp_path / "pair.geo.cc.tif"
    with rasterio.open(pha_path, "w", driver="GTiff", height=h, width=w, count=1, dtype="float32", crs="EPSG:4326", transform=tf) as dst:
        dst.write(phase, 1)
    with rasterio.open(coh_path, "w", driver="GTiff", height=h, width=w, count=1, dtype="uint8", crs="EPSG:4326", transform=tf) as dst:
        dst.write(coh_u8, 1)

    # Full read masks 0.0 to NaN and auto-scales uint8 coherence into [0, 1]
    full = sar.read_interferogram(pha_path, coh_path)
    assert full.units == "rad"
    assert full.metadata["mode"] == "wrapped_phase_file"
    assert full.metadata["coherence_source"] == "file"
    assert full.metadata["coherence_scaled_from_uint8"] is True
    assert np.all(np.isnan(full.array[:6, :]))
    assert full.coherence is not None
    assert np.all(np.isnan(full.coherence[:6, :]))
    assert 0.35 <= float(np.nanmin(full.coherence)) <= 0.50
    assert float(np.nanmax(full.coherence)) <= 1.0

    # Windowed bounds read crops accurately
    cropped = sar.read_interferogram(pha_path, coh_path, bounds=(14.1, 37.7, 14.3, 37.9))
    assert cropped.shape == (20, 20)
    assert cropped.coherence is not None and cropped.coherence.shape == (20, 20)


def test_interferogram_warns_and_blocks_velocity_rewrap() -> None:
    vel = sar.RasterProduct(
        array=np.full((16, 16), -12.5, dtype=np.float64),
        units="mm/yr",
        metadata={"dataset": "velocity", "unit_attr": "mm/yr"},
        product_path="124D_05166_242921.geo.vlos_eur.tif",
    )
    with pytest.warns(UserWarning, match="velocity/displacement product"):
        rewrapped = sar.interferogram(vel)
    assert rewrapped.metadata["velocity_rewrap_warning"] is True
    assert "warning" in rewrapped.metadata

    with pytest.raises(ValueError, match="velocity/displacement product"):
        sar.interferogram(vel, strict=True)


def test_phase_unwrap_snaphu_mask_and_cost_defo() -> None:
    if not sar.probe_tops_backends()["snaphu"]:
        pytest.skip("snaphu not installed")

    yy, xx = np.mgrid[0:64, 0:64]
    true_phase = -6.0 * np.exp(-(((xx - 34) ** 2 + (yy - 34) ** 2) / (2 * 9.0 ** 2)))
    wrapped = np.angle(np.exp(1j * true_phase))
    wrapped[:10, :] = np.nan
    wrapped[:, :8] = np.nan
    coh = np.full((64, 64), 0.90, dtype=np.float64)
    coh[:10, :] = np.nan
    coh[:, :8] = np.nan
    ifg = sar.RasterProduct(array=wrapped, coherence=coh, units="rad")

    unw = sar.phase_unwrap(ifg, mode="snaphu", cost="defo", output_units="rad")
    assert unw.metadata["engine"] == "snaphu-py-mcf"
    assert unw.metadata["snaphu_cost"] == "defo"
    assert np.all(np.isnan(unw.array[:10, :]))
    assert np.all(np.isnan(unw.array[:, :8]))
    valid = np.isfinite(unw.array)
    diff = (unw.array[valid] - np.median(unw.array[valid])) - (true_phase[valid] - np.median(true_phase[valid]))
    assert float(np.max(np.abs(diff))) < 0.05


def test_loop_closure_check_removes_constant_reference_offsets() -> None:
    p12 = sar.RasterProduct(array=np.full((32, 32), 1.0 + 1.65), units="rad")
    p23 = sar.RasterProduct(array=np.full((32, 32), -0.4 - 0.90), units="rad")
    p13 = sar.RasterProduct(array=np.full((32, 32), 0.6), units="rad")

    lc_ok = sar.loop_closure_check(p12, p23, p13, remove_offset=True)
    assert lc_ok.metadata["passed"] is True
    assert lc_ok.metadata["offset_removed"] is True
    assert lc_ok.metadata["reference_offset_rad"] == pytest.approx(0.75, abs=1e-4)
    assert lc_ok.metadata["nonzero_ambiguity_pixels"] == 0

    # Localized 2π unwrapping jump is still caught accurately
    p13_jump = np.full((32, 32), 0.6)
    p13_jump[8:24, 8:24] += 2.0 * np.pi
    lc_bad = sar.loop_closure_check(p12, p23, sar.RasterProduct(array=p13_jump, units="rad"), remove_offset=True)
    assert lc_bad.metadata["nonzero_ambiguity_pixels"] == 256
    assert lc_bad.metadata["passed"] is False


def test_atmospheric_correction_honors_explicit_doin_elevation() -> None:
    yy, xx = np.mgrid[0:32, 0:32]
    # Low linear correlation between phase and DEM (< 0.3), yet explicit doin_elevation must still fit DEM
    rng = np.random.default_rng(123)
    dem = 1000.0 * np.exp(-(((xx - 16) ** 2 + (yy - 16) ** 2) / 180.0))
    phase = rng.normal(0.0, 1.0, size=(32, 32)) + 0.0001 * dem
    prod = sar.RasterProduct(array=phase, units="rad")

    with pytest.raises(ValueError, match="requires a DEM"):
        sar.atmospheric_correction(prod, dem=None, method="doin_elevation")

    res = sar.atmospheric_correction(prod, dem=sar.RasterProduct(array=dem, units="m"), method="doin_elevation")
    assert res.metadata["used_dem"] is True
    assert res.metadata["method_applied"] == "phase_elevation_and_ramp"


