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
    assert len(data["operators"]) == 25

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


def test_sbas_timeseries_irregular_dates_wls_reference_and_hdf5(tmp_path: Path) -> None:
    import h5py

    dates = ["2025-01-01", "2025-01-07", "2025-01-19", "2025-02-12"]  # 6, 12, 24 day intervals
    t_days = np.array([0.0, 6.0, 18.0, 42.0])
    t_yr = t_days / 365.25
    pairs = [(0, 1), (1, 2), (2, 3), (0, 2), (1, 3)]

    h, w = 20, 24
    yy, xx = np.mgrid[0:h, 0:w]
    true_vel = -40.0 * np.exp(-(((xx - 12) ** 2 + (yy - 10) ** 2) / 30.0))  # mm/yr relative to corner (0,0)
    true_vel -= true_vel[0, 0]
    tf = (14.75, 0.01, 0.0, 37.95, 0.0, -0.01)

    ifgs = []
    for i, (a, b) in enumerate(pairs):
        # Add constant offset per interferogram to prove reference point subtraction removes it
        d_mm = true_vel * (t_yr[b] - t_yr[a]) + (i + 1) * 5.0
        coh = np.full((h, w), 0.9 if i < 4 else 0.7, dtype=np.float64)
        ifgs.append(sar.RasterProduct(array=d_mm, coherence=coh, transform=tf, units="mm"))

    ts = sar.sbas_timeseries(
        ifgs,
        date_pairs=pairs,
        dates=dates,
        reference_point=(0, 0),
        weighting="coherence",
    )
    assert isinstance(ts, sar.TimeSeriesProduct)
    assert ts.shape == (4, h, w)
    assert ts.metadata["is_connected"] is True
    assert ts.metadata["solver"] == "sbas-wls"
    assert float(np.max(np.abs(ts.velocity - true_vel))) < 1e-2
    assert float(np.max(np.abs(ts.displacement[0]))) < 1e-6
    assert float(np.nanmean(ts.temporal_coherence)) > 0.999

    pt = ts.point_timeseries(14.75 + 12.5 * 0.01, 37.95 - 10.5 * 0.01)
    assert pt["row"] == 10 and pt["col"] == 12
    assert pt["velocity_mm_yr"] == pytest.approx(float(true_vel[10, 12]), abs=0.05)

    h5_path = ts.save_hdf5(tmp_path / "ts.h5")
    with h5py.File(h5_path, "r") as hf:
        assert hf["timeseries"].shape == (4, h, w)
        assert hf["velocity"].shape == (h, w)
        assert hf["velocityStd"].shape == (h, w)
        assert hf["temporalCoherence"].shape == (h, w)
        assert hf.attrs["SOFTWARE"] == "sarlab"
        assert hf.attrs["REF_Y"] == 0 and hf.attrs["REF_X"] == 0

    vel_prod = ts.to_velocity_product()
    assert vel_prod.units == "mm/yr"
    assert vel_prod.metadata["dataset"] == "velocity"


def test_sbas_disconnected_network_uses_nsbas_regularization() -> None:
    dates = ["2025-01-01", "2025-01-13", "2025-01-25", "2025-02-06"]
    pairs = [(0, 1), (2, 3)]  # Missing bridge (1, 2) -> 2 components
    dt_yr = 12.0 / 365.25
    true_vel = np.full((12, 12), -20.0, dtype=np.float64)
    ifgs = [
        sar.RasterProduct(array=true_vel * dt_yr, units="mm"),
        sar.RasterProduct(array=true_vel * dt_yr, units="mm"),
    ]
    ts = sar.sbas_invert(ifgs, date_pairs=pairs, dates=dates, return_timeseries=True)
    assert isinstance(ts, sar.TimeSeriesProduct)
    assert ts.metadata["network_components"] == 2
    assert ts.metadata["is_connected"] is False
    assert ts.metadata["solver"] == "nsbas-regularized"
    assert np.all(np.isfinite(ts.velocity))


def test_network_loop_closure_discovers_triangles_and_flags_bad_pair() -> None:
    pairs = [(0, 1), (1, 2), (0, 2), (2, 3), (1, 3)]  # 2 closed triangles: (0,1,2) & (1,2,3)
    base_val = [1.0, 2.0, 3.0, 0.5, 2.5]
    ifgs = []
    for idx, v in enumerate(base_val):
        arr = np.full((24, 24), v + 0.3 * idx, dtype=np.float64)
        if idx == 1:
            arr[6:18, 6:18] += 2.0 * np.pi  # Inject unwrap error in pair (1,2), shared by both triangles
        ifgs.append(sar.RasterProduct(array=arr, units="rad"))

    qa = sar.network_loop_closure(ifgs, pairs, tolerance_rad=1.5, remove_offset=True)
    assert qa["triangle_count"] == 2
    assert qa["failed_triangles"] == 2
    assert qa["passed"] is False
    assert 1 in qa["flagged_interferograms"]


def test_spatiotemporal_filter_suppresses_turbulent_aps_preserves_signal() -> None:
    rng = np.random.default_rng(7)
    dates = ["2025-01-01", "2025-01-13", "2025-01-25", "2025-02-06", "2025-02-18", "2025-03-02"]
    t_yr = (np.arange(len(dates)) * 12.0) / 365.25
    h, w = 32, 32
    yy, xx = np.mgrid[0:h, 0:w]
    vel = -30.0 * np.exp(-(((xx - 16) ** 2 + (yy - 16) ** 2) / 25.0))
    disp_true = vel[None, :, :] * t_yr[:, None, None]

    # Inject broad, temporally uncorrelated atmospheric blobs (zero at epoch 0)
    aps = np.zeros_like(disp_true)
    for ti in range(1, len(dates)):
        blob = ndimage.gaussian_filter(rng.normal(0.0, 20.0, size=(h, w)), sigma=6.0)
        aps[ti] = blob
    ts_noisy = sar.TimeSeriesProduct(
        dates=dates,
        displacement=disp_true + aps,
        velocity=vel,
        velocity_std=np.zeros((h, w)),
        temporal_coherence=np.ones((h, w)),
    )
    ts_clean = sar.spatiotemporal_filter(ts_noisy, spatial_sigma_px=3.0, temporal_sigma_days=25.0)
    assert ts_clean.metadata["spatiotemporal_filtered"] is True
    err_before = float(np.sqrt(np.mean((ts_noisy.displacement[1:] - disp_true[1:]) ** 2)))
    err_after = float(np.sqrt(np.mean((ts_clean.displacement[1:] - disp_true[1:]) ** 2)))
    assert err_after < err_before


def test_los_decompose_per_pixel_enu_recovers_varying_incidence() -> None:
    h, w = 24, 30
    inc_a = np.deg2rad(np.linspace(30.0, 46.0, w))[None, :] * np.ones((h, 1))
    inc_d = np.deg2rad(np.linspace(45.0, 29.0, w))[None, :] * np.ones((h, 1))
    az_a, az_d = math.radians(-13.0), math.radians(-167.0)

    ea, na, ua = -np.sin(inc_a) * math.cos(az_a), np.sin(inc_a) * math.sin(az_a), np.cos(inc_a)
    ed, nd, ud = -np.sin(inc_d) * math.cos(az_d), np.sin(inc_d) * math.sin(az_d), np.cos(inc_d)

    true_u = -25.0
    true_e = 15.0
    asc = sar.RasterProduct(array=ea * true_e + ua * true_u, units="mm/yr")
    desc = sar.RasterProduct(array=ed * true_e + ud * true_u, units="mm/yr")

    vert = sar.los_decompose(
        asc,
        desc,
        asc_enu=(sar.RasterProduct(ea), sar.RasterProduct(na), sar.RasterProduct(ua)),
        desc_enu=(sar.RasterProduct(ed), sar.RasterProduct(nd), sar.RasterProduct(ud)),
        output_component="vertical",
    )
    east = sar.los_decompose(
        asc,
        desc,
        asc_enu=(sar.RasterProduct(ea), sar.RasterProduct(na), sar.RasterProduct(ua)),
        desc_enu=(sar.RasterProduct(ed), sar.RasterProduct(nd), sar.RasterProduct(ud)),
        output_component="east",
    )
    assert vert.metadata["per_pixel_enu"] is True
    assert float(np.nanmax(np.abs(vert.array - true_u))) < 1e-6
    assert float(np.nanmax(np.abs(east.array - true_e))) < 1e-6


def test_multimission_readers_and_geotiff_provenance_tags(tmp_path: Path) -> None:
    import h5py

    h, w = 16, 20
    x = np.linspace(14.0, 14.19, w)
    y = np.linspace(37.5, 37.65, h)  # Ascending y to verify auto north-up flip

    # 1. NISAR GUNW
    nisar_p = tmp_path / "NISAR_L2_GUNW.h5"
    with h5py.File(nisar_p, "w") as hf:
        g = hf.create_group("/science/LSAR/GUNW/grids/frequencyA/unwrappedInterferogram/HH")
        g.create_dataset("unwrappedPhase", data=np.full((h, w), 2.5, dtype=np.float32))
        g.create_dataset("coherenceMagnitude", data=np.full((h, w), 0.85, dtype=np.float32))
        ug = hf["/science/LSAR/GUNW/grids/frequencyA/unwrappedInterferogram"]
        ug.create_dataset("xCoordinates", data=x)
        ug.create_dataset("yCoordinates", data=y)
        ug.create_dataset("projection", data=np.int32(32633))
    pn = sar.read(nisar_p)
    assert pn.metadata["mission"] == "NISAR"
    assert pn.crs == "EPSG:32633"
    assert pn.s1_metadata["wavelength_m"] == pytest.approx(sar.NISAR_LBAND_WAVELENGTH_M, abs=1e-6)
    assert pn.coherence is not None and float(np.nanmean(pn.coherence)) == pytest.approx(0.85, abs=1e-4)

    # 2. OPERA DISP-S1
    opera_p = tmp_path / "OPERA_DISP_S1.nc"
    with h5py.File(opera_p, "w") as hf:
        ds = hf.create_dataset("displacement", data=np.full((h, w), -0.02, dtype=np.float32))
        ds.attrs["units"] = "meters"
        hf.create_dataset("temporal_coherence", data=np.full((h, w), 0.91, dtype=np.float32))
        hf.create_dataset("x", data=x)
        hf.create_dataset("y", data=y[::-1])
        sr = hf.create_dataset("spatial_ref", data=np.int32(0))
        sr.attrs["epsg_code"] = 32611
    po = sar.read(opera_p)
    assert po.metadata["mission"] == "OPERA-DISP-S1"
    assert po.crs == "EPSG:32611"
    assert po.units == "meters"
    assert float(np.nanmean(po.array)) == pytest.approx(-0.02, abs=1e-5)

    # 3. ARIA S1 GUNW
    aria_p = tmp_path / "S1-GUNW.nc"
    with h5py.File(aria_p, "w") as hf:
        g = hf.create_group("/science/grids/data")
        g.create_dataset("unwrappedPhase", data=np.full((h, w), -1.2, dtype=np.float32))
        g.create_dataset("coherence", data=np.full((h, w), 0.77, dtype=np.float32))
        g.create_dataset("longitude", data=x)
        g.create_dataset("latitude", data=y[::-1])
    pa = sar.read(aria_p)
    assert pa.metadata["mission"] == "ARIA-S1-GUNW"
    assert pa.units == "rad"
    assert float(np.nanmean(pa.array)) == pytest.approx(-1.2, abs=1e-5)

    # 4. GeoTIFF CF/provenance tags
    out_tif = sar.write_geotiff(pn, tmp_path / "prov.tif")
    with rasterio.open(out_tif) as src:
        tags = src.tags()
        assert tags["SOFTWARE"] == "sarlab"
        assert tags["SARLAB_VERSION"] == sar.__version__
        assert tags["UNITS"] == "rad"
        assert float(tags["WAVELENGTH_M"]) == pytest.approx(sar.NISAR_LBAND_WAVELENGTH_M, abs=1e-6)


def test_goldstein_float32_and_tiled_snaphu() -> None:
    yy, xx = np.mgrid[0:64, 0:64]
    true_phase = -4.5 * np.exp(-(((xx - 32) ** 2 + (yy - 32) ** 2) / (2 * 9.0 ** 2)))
    wrapped = np.angle(np.exp(1j * true_phase))
    ifg = sar.RasterProduct(array=wrapped, coherence=np.full((64, 64), 0.9), units="rad")

    f32 = sar.goldstein_filter(ifg, alpha=0.75, adaptive=True, fft_size=32, device="cpu", dtype="float32")
    f64 = sar.goldstein_filter(ifg, alpha=0.75, adaptive=True, fft_size=32, device="cpu", dtype="float64")
    assert f32.metadata["working_dtype"] == "float32"
    diff = float(np.nanmax(np.abs(np.angle(np.exp(1j * (f32.array - f64.array))))))
    assert diff < 1e-4

    if sar.probe_tops_backends()["snaphu"]:
        unw = sar.phase_unwrap(ifg, mode="snaphu", ntiles=(2, 2), tile_overlap=16, nproc=1, output_units="rad")
        assert unw.metadata["snaphu_ntiles"] == [2, 2]
        assert unw.metadata["snaphu_nproc"] == 1
        err = (unw.array - np.nanmedian(unw.array)) - (true_phase - np.nanmedian(true_phase))
        assert float(np.nanmax(np.abs(err))) < 0.05


def test_nisar_gcov_gslc_and_gunw_ionosphere_end_to_end(tmp_path: Path) -> None:
    import h5py

    h, w = 48, 48
    x = np.linspace(500000.0, 500000.0 + (w - 1) * 10.0, w)
    y = np.linspace(4180000.0 + (h - 1) * 10.0, 4180000.0, h)
    freq_hz = 1.257e9
    wl_m = sar.SPEED_OF_LIGHT_M_S / freq_hz

    # 1. NISAR GUNW with ionospherePhaseScreen subtraction + exact centerFrequency wavelength
    gunw_p = tmp_path / "NISAR_GUNW_IONO.h5"
    with h5py.File(gunw_p, "w") as hf:
        ug = hf.create_group("/science/LSAR/GUNW/grids/frequencyA/unwrappedInterferogram")
        ug.create_dataset("xCoordinates", data=x)
        ug.create_dataset("yCoordinates", data=y)
        ug.create_dataset("projection", data=np.int32(32633))
        hf["/science/LSAR/GUNW/grids/frequencyA"].create_dataset("centerFrequency", data=np.float64(freq_hz))
        pol = ug.create_group("HH")
        pol.create_dataset("unwrappedPhase", data=np.full((h, w), 3.2, dtype=np.float32))
        pol.create_dataset("coherenceMagnitude", data=np.full((h, w), 0.88, dtype=np.float32))
        pol.create_dataset("ionospherePhaseScreen", data=np.full((h, w), 1.2, dtype=np.float32))

    pg_corr = sar.read_nisar_gunw(gunw_p, apply_ionosphere=True)
    assert pg_corr.metadata["ionosphere_corrected"] is True
    assert pg_corr.metadata["polarization"] == "HH"
    assert pg_corr.s1_metadata["wavelength_m"] == pytest.approx(wl_m, abs=1e-6)
    assert float(np.nanmean(pg_corr.array)) == pytest.approx(2.0, abs=1e-5)

    # 2. NISAR GCOV dual-pol backscatter -> calibrate & dualpol_indices
    gcov_p = tmp_path / "NISAR_GCOV.h5"
    with h5py.File(gcov_p, "w") as hf:
        fg = hf.create_group("/science/LSAR/GCOV/grids/frequencyA")
        fg.create_dataset("HHHH", data=np.full((h, w), 0.25, dtype=np.float32))
        fg.create_dataset("HVHV", data=np.full((h, w), 0.05, dtype=np.float32))
        fg.create_dataset("xCoordinates", data=x)
        fg.create_dataset("yCoordinates", data=y)
        fg.create_dataset("projection", data=np.int32(32633))

    hh = sar.read(gcov_p)  # auto-dispatch read_nisar_gcov
    hv = sar.read_nisar_gcov(gcov_p, term="HVHV")
    assert hh.metadata["product_type"] == "GCOV"
    assert hh.units == "linear_gamma0"
    hh_db = sar.calibrate(hh, to_db=True)
    assert float(np.nanmean(hh_db.array)) == pytest.approx(10.0 * math.log10(0.25), abs=1e-2)
    rvi = sar.dualpol_indices(hh, hv)
    assert float(np.nanmean(rvi.array)) == pytest.approx(4.0 * 0.05 / (0.25 + 0.05), abs=1e-3)

    # 3. NISAR GSLC complex pair -> interferogram -> goldstein -> unwrap (mm) recovers L-band bowl!
    yy, xx = np.mgrid[0:h, 0:w]
    true_mm = -40.0 * np.exp(-(((xx - w / 2) ** 2 + (yy - h / 2) ** 2) / (2 * 8.0 ** 2)))
    def_rad = (4.0 * math.pi / (wl_m * 1000.0)) * true_mm
    rng = np.random.default_rng(11)
    phi1 = rng.uniform(-math.pi, math.pi, (h, w))
    slc1 = np.exp(1j * phi1).astype(np.complex64)
    slc2 = np.exp(1j * (phi1 - def_rad)).astype(np.complex64)

    g1_p, g2_p = tmp_path / "NISAR_GSLC_1.h5", tmp_path / "NISAR_GSLC_2.h5"
    for path, arr in ((g1_p, slc1), (g2_p, slc2)):
        with h5py.File(path, "w") as hf:
            fg = hf.create_group("/science/LSAR/GSLC/grids/frequencyA")
            fg.create_dataset("HH", data=arr)
            fg.create_dataset("centerFrequency", data=np.float64(freq_hz))
            fg.create_dataset("xCoordinates", data=x)
            fg.create_dataset("yCoordinates", data=y)
            fg.create_dataset("projection", data=np.int32(32633))

    g1 = sar.read(g1_p)  # auto-dispatch read_nisar_gslc
    g2 = sar.read(g2_p)
    assert g1.metadata["product_type"] == "GSLC"
    assert g1.is_complex is True
    assert g1.s1_metadata["wavelength_m"] == pytest.approx(wl_m, abs=1e-6)

    ifg = sar.interferogram(g1, g2, coherence_window=5)
    filt = sar.goldstein_filter(ifg, alpha=0.75, adaptive=True, fft_size=32, device="cpu")
    unw_mm = sar.phase_unwrap(filt, mode="auto", output_units="mm")
    diff = (unw_mm.array - np.nanmedian(unw_mm.array)) - (true_mm - np.nanmedian(true_mm))
    assert float(np.sqrt(np.mean(diff ** 2))) < 2.5


def test_lazy_hdf5_window_slicing_masks_and_stream_support(tmp_path: Path) -> None:
    import io as _io
    import h5py

    h, w = 40, 40
    x = np.linspace(500000.0, 500000.0 + (w - 1) * 20.0, w)
    y = np.linspace(4180000.0 + (h - 1) * 20.0, 4180000.0, h)
    freq_nisar = 1.229e9
    freq_s1 = 5.405e9

    # 1. NISAR GUNW via file-like stream + lazy window + validDataMask
    gunw_p = tmp_path / "gunw_win.h5"
    vmask = np.ones((h, w), dtype=np.uint8)
    vmask[:4, :] = 0
    with h5py.File(gunw_p, "w") as hf:
        ug = hf.create_group("/science/LSAR/GUNW/grids/frequencyA/unwrappedInterferogram")
        ug.create_dataset("xCoordinates", data=x)
        ug.create_dataset("yCoordinates", data=y)
        ug.create_dataset("projection", data=np.int32(32642))
        hf["/science/LSAR/GUNW/grids/frequencyA"].create_dataset("centerFrequency", data=np.float64(freq_nisar))
        pol = ug.create_group("HH")
        pol.create_dataset("unwrappedPhase", data=np.full((h, w), 1.5, dtype=np.float32))
        pol.create_dataset("coherenceMagnitude", data=np.full((h, w), 0.75, dtype=np.float32))
        pol.create_dataset("validDataMask", data=vmask)

    raw_bytes = gunw_p.read_bytes()
    gw = sar.read_nisar_gunw(_io.BytesIO(raw_bytes), window=(8, 0, 16, 16))
    assert gw.shape == (16, 16)
    assert gw.metadata["full_shape"] == [40, 40]
    assert np.all(np.isnan(gw.array[:4, :]))
    assert np.all(np.isfinite(gw.array[4:, :]))
    assert gw.transform[0] == pytest.approx(x[0] - 10.0 + 8 * 20.0, abs=1e-4)

    # 2. NISAR GCOV & GSLC lazy window slicing
    gcov_p = tmp_path / "gcov_win.h5"
    with h5py.File(gcov_p, "w") as hf:
        fg = hf.create_group("/science/LSAR/GCOV/grids/frequencyA")
        fg.create_dataset("HHHH", data=np.full((h, w), 0.2, dtype=np.float32))
        fg.create_dataset("xCoordinates", data=x)
        fg.create_dataset("yCoordinates", data=y)
        fg.create_dataset("projection", data=np.int32(32642))
    gc = sar.read_nisar_gcov(gcov_p, window=(4, 6, 12, 10))
    assert gc.shape == (10, 12)
    assert gc.metadata["full_shape"] == [40, 40]
    assert gc.transform[0] == pytest.approx(x[0] - 10.0 + 4 * 20.0, abs=1e-4)
    assert gc.transform[3] == pytest.approx(y[0] + 10.0 - 6 * 20.0, abs=1e-4)

    gslc_p = tmp_path / "gslc_win.h5"
    with h5py.File(gslc_p, "w") as hf:
        fg = hf.create_group("/science/LSAR/GSLC/grids/frequencyA")
        fg.create_dataset("HH", data=np.full((h, w), 0.5 + 0.3j, dtype=np.complex64))
        fg.create_dataset("xCoordinates", data=x)
        fg.create_dataset("yCoordinates", data=y)
        fg.create_dataset("projection", data=np.int32(32642))
    gs = sar.read_nisar_gslc(gslc_p, window=(4, 6, 12, 10))
    assert gs.shape == (10, 12)
    assert gs.is_complex is True
    assert gs.metadata["full_shape"] == [40, 40]

    # 3. OPERA DISP-S1 lazy window + recommended_mask + radar_center_frequency
    opera_p = tmp_path / "opera_win.nc"
    rmask = np.ones((h, w), dtype=np.uint8)
    rmask[2:5, 2:5] = 0
    with h5py.File(opera_p, "w") as hf:
        ds = hf.create_dataset("displacement", data=np.full((h, w), -0.005, dtype=np.float32))
        ds.attrs["units"] = "meters"
        hf.create_dataset("temporal_coherence", data=np.full((h, w), 0.85, dtype=np.float32))
        hf.create_dataset("recommended_mask", data=rmask)
        hf.create_dataset("x", data=x)
        hf.create_dataset("y", data=y)
        sr = hf.create_dataset("spatial_ref", data=np.int64(0))
        sr.attrs["epsg_code"] = 32612
        hf.create_group("/identification").create_dataset("radar_center_frequency", data=np.float64(freq_s1))
    op = sar.read_opera_disp(opera_p, apply_recommended_mask=True, window=(2, 2, 12, 12))
    assert op.shape == (12, 12)
    assert op.metadata["recommended_mask_applied"] is True
    assert op.s1_metadata["wavelength_m"] == pytest.approx(sar.SPEED_OF_LIGHT_M_S / freq_s1, abs=1e-6)
    assert np.all(np.isnan(op.array[0:3, 0:3]))
    assert np.all(np.isfinite(op.array[4:, 4:]))

    # 4. ARIA S1-GUNW lazy window + centerFrequency
    aria_p = tmp_path / "aria_win.nc"
    with h5py.File(aria_p, "w") as hf:
        g = hf.create_group("/science/grids/data")
        g.create_dataset("unwrappedPhase", data=np.full((h, w), 0.8, dtype=np.float32))
        g.create_dataset("coherence", data=np.full((h, w), 0.6, dtype=np.float32))
        g.create_dataset("longitude", data=np.linspace(14.5, 15.3, w))
        g.create_dataset("latitude", data=np.linspace(38.0, 37.3, h))
        hf.create_group("/science/radarMetaData").create_dataset("centerFrequency", data=np.float32(freq_s1))
    ar = sar.read_aria_gunw(aria_p, window=(2, 2, 12, 12))
    assert ar.shape == (12, 12)
    assert ar.metadata["full_shape"] == [40, 40]
    assert ar.s1_metadata["wavelength_m"] == pytest.approx(sar.SPEED_OF_LIGHT_M_S / freq_s1, abs=1e-5)


def test_wgs84_ecef_roundtrip_and_hermite_pva_acceleration() -> None:
    lons = np.array([0.0, -0.187, 15.0, -120.5, 179.9])
    lats = np.array([0.0, 5.6037, 37.75, 45.2, -77.8])
    hs = np.array([0.0, 62.0, 3329.0, 1200.0, 150.0])

    xyz = sar.llh_to_ecef(lons, lats, hs)
    lon2, lat2, h2 = sar.ecef_to_llh(xyz)
    assert float(np.max(np.abs(lon2 - lons))) < 1e-7
    assert float(np.max(np.abs(lat2 - lats))) < 1e-7
    assert float(np.max(np.abs(h2 - hs))) < 1e-4

    eof_bytes, radius, omega, t0_s = _make_circular_orbit_eof(t_step_s=10.0, count=12)
    track = sar.parse_poeorb_eof(eof_bytes)
    offsets = np.arange(5.0, 100.0, 10.0)
    pos, vel, acc = sar.interpolate_orbit_hermite_pva(track, t0_s + offsets)
    true_acc = -(omega ** 2) * pos
    assert float(np.max(np.linalg.norm(acc - true_acc, axis=1))) < 1e-3
    assert vel.shape == pos.shape


def test_tops_xml_geo_to_radar_deramp_and_backgeocode() -> None:
    t0 = datetime(2026, 10, 30, 5, 4, 0, tzinfo=timezone.utc)
    r_sat = 7071000.0
    v_sat = 7500.0
    omega = v_sat / r_sat
    osvs = []
    for i in range(12):
        dt = i * 5.0
        utc = (t0 + timedelta(seconds=dt)).strftime("%Y-%m-%dT%H:%M:%S.%f")
        a = omega * dt
        x, y, z = r_sat * math.cos(a), 0.0, r_sat * math.sin(a)
        vx, vy, vz = -r_sat * omega * math.sin(a), 0.0, r_sat * omega * math.cos(a)
        osvs.append(
            f"<orbit><time>{utc}</time><position><x>{x}</x><y>{y}</y><z>{z}</z></position>"
            f"<velocity><x>{vx}</x><y>{vy}</y><z>{vz}</z></velocity></orbit>"
        )
    burst_t = (t0 + timedelta(seconds=20.0)).strftime("%Y-%m-%dT%H:%M:%S.%f")
    xml = f"""
    <product>
      <adsHeader>
        <missionId>S1D</missionId><swath>IW1</swath><polarisation>VV</polarisation>
      </adsHeader>
      <generalAnnotation>
        <orbitList>{''.join(osvs)}</orbitList>
        <productInformation>
          <pass>Descending</pass>
          <radarFrequency>5.40500045433435e9</radarFrequency>
          <azimuthSteeringRate>1.590368784</azimuthSteeringRate>
          <rangeSamplingRate>6.434523812571428e7</rangeSamplingRate>
        </productInformation>
      </generalAnnotation>
      <imageAnnotation>
        <imageInformation>
          <azimuthTimeInterval>2.0555563e-3</azimuthTimeInterval>
          <rangePixelSpacing>2.329562</rangePixelSpacing>
          <slantRangeTime>5.3e-3</slantRangeTime>
          <numberOfLines>1500</numberOfLines>
          <numberOfSamples>2000</numberOfSamples>
        </imageInformation>
      </imageAnnotation>
      <swathTiming>
        <linesPerBurst>1500</linesPerBurst>
        <samplesPerBurst>2000</samplesPerBurst>
        <burstList>
          <burst>
            <azimuthTime>{burst_t}</azimuthTime>
            <sensingTime>{burst_t}</sensingTime>
            <byteOffset>100</byteOffset>
            <burstId>265044</burstId>
            <firstValidSample>0 0 0</firstValidSample>
            <lastValidSample>1999 1999 1999</lastValidSample>
          </burst>
        </burstList>
      </swathTiming>
      <dopplerCentroid><dcEstimateList>
        <dcEstimate>
          <azimuthTime>{burst_t}</azimuthTime>
          <t0>5.3e-3</t0>
          <geometryDcPolynomial>-0.5 -100.0</geometryDcPolynomial>
          <dataDcPolynomial>-1.0 -50.0</dataDcPolynomial>
        </dcEstimate>
      </dcEstimateList></dopplerCentroid>
      <azimuthFmRate><azimuthFmRateList>
        <azimuthFmRate>
          <azimuthTime>{burst_t}</azimuthTime>
          <t0>5.3e-3</t0>
          <azimuthFmRatePolynomial>-2327.0 4.5e5</azimuthFmRatePolynomial>
        </azimuthFmRate>
      </azimuthFmRateList></azimuthFmRate>
      <geolocationGrid><geolocationGridPointList></geolocationGridPointList></geolocationGrid>
    </product>
    """.encode("utf-8")

    swath = sar.parse_s1_tops_xml(xml)
    assert swath.mission == "S1D"
    assert len(swath.bursts) == 1
    assert swath.bursts[0].burst_id == 265044

    # Deramp / reramp exact round-trip
    ln = np.arange(32, dtype=np.float64)[:, None]
    sp = np.arange(32, dtype=np.float64)[None, :]
    phi, params = sar.compute_tops_deramp_phase(swath, 0, lines=ln, samples=sp)
    assert params["k_s_hz_s"] > 0.0
    assert params["k_a_mid_hz_s"] < 0.0
    rng = np.random.default_rng(5)
    z = rng.normal(size=(32, 32)) + 1j * rng.normal(size=(32, 32))
    z_rt = sar.reramp_burst(sar.deramp_burst(z, phi), phi)
    assert float(np.max(np.abs(z_rt - z))) < 1e-12

    # Back-geocode identical swaths -> zero shift & zero phase; shifted orbit -> exact topo phase
    lats = np.array([15.0, 15.1])
    lons = np.array([2.0, 2.1])
    hs = np.array([0.0, 500.0])
    bg0 = sar.tops_backgeocode(swath, swath, lons, lats, hs)
    assert float(np.max(np.abs(bg0["delta_line"]))) < 1e-9
    assert float(np.max(np.abs(bg0["slant_range_diff_m"]))) < 1e-9

    # Shift secondary orbit cross-track by +100 m along Y
    shifted_vecs = [
        sar.OrbitStateVector(v.utc_iso, v.timestamp_s, v.x, v.y + 100.0, v.z, v.vx, v.vy, v.vz)
        for v in swath.orbit.vectors
    ]
    sec = swath.with_orbit(sar.OrbitTrack(swath.mission, swath.orbit.reference_utc, shifted_vecs))
    bg = sar.tops_backgeocode(swath, sec, lons, lats, hs)
    expected_phi = -(4.0 * math.pi / swath.wavelength_m) * bg["slant_range_diff_m"]
    assert float(np.max(np.abs(bg["topo_phase_rad"] - expected_phi))) < 1e-9
    assert float(np.max(np.abs(bg["slant_range_diff_m"]))) > 0.1


def _make_synthetic_two_burst_swath(
    *,
    orbit_y_offset_m: float = 0.0,
    azimuth_time_shift_s: float = 0.0,
    lines_per_burst: int = 80,
    samples_per_burst: int = 64,
    overlap_lines: int = 24,
) -> tuple[bytes, sar.S1TopsSwath]:
    """Build a realistic Sentinel-1 IW1 2-burst annotation XML with circular LEO orbit."""
    t0 = datetime(2026, 10, 24, 5, 4, 0, tzinfo=timezone.utc)
    r_sat = 7071000.0
    v_sat = 7500.0
    omega = v_sat / r_sat
    az_dt = 2.0555563e-3
    rg_fs = 6.434523812571428e7
    slant_t0 = 5.3e-3

    osvs = []
    for i in range(16):
        dt = i * 5.0
        utc = (t0 + timedelta(seconds=dt)).strftime("%Y-%m-%dT%H:%M:%S.%f")
        a = omega * dt
        x, y, z = r_sat * math.cos(a), orbit_y_offset_m, r_sat * math.sin(a)
        vx, vy, vz = -r_sat * omega * math.sin(a), 0.0, r_sat * omega * math.cos(a)
        osvs.append(
            f"<orbit><time>{utc}</time><position><x>{x}</x><y>{y}</y><z>{z}</z></position>"
            f"<velocity><x>{vx}</x><y>{vy}</y><z>{vz}</z></velocity></orbit>"
        )

    b0_dt = 20.0 + azimuth_time_shift_s
    b1_dt = b0_dt + (lines_per_burst - overlap_lines) * az_dt
    b0_t = (t0 + timedelta(seconds=b0_dt)).strftime("%Y-%m-%dT%H:%M:%S.%f")
    b1_t = (t0 + timedelta(seconds=b1_dt)).strftime("%Y-%m-%dT%H:%M:%S.%f")
    fvs = " ".join(["0"] * lines_per_burst)
    lvs = " ".join([str(samples_per_burst - 1)] * lines_per_burst)

    xml = f"""
    <product>
      <adsHeader><missionId>S1C</missionId><swath>IW1</swath><polarisation>VV</polarisation></adsHeader>
      <generalAnnotation>
        <orbitList>{''.join(osvs)}</orbitList>
        <productInformation>
          <pass>Descending</pass>
          <radarFrequency>5.40500045433435e9</radarFrequency>
          <azimuthSteeringRate>1.590368784</azimuthSteeringRate>
          <rangeSamplingRate>{rg_fs}</rangeSamplingRate>
        </productInformation>
      </generalAnnotation>
      <imageAnnotation><imageInformation>
        <azimuthTimeInterval>{az_dt}</azimuthTimeInterval>
        <rangePixelSpacing>2.329562</rangePixelSpacing>
        <slantRangeTime>{slant_t0}</slantRangeTime>
        <numberOfLines>{2 * lines_per_burst}</numberOfLines>
        <numberOfSamples>{samples_per_burst}</numberOfSamples>
      </imageInformation></imageAnnotation>
      <swathTiming>
        <linesPerBurst>{lines_per_burst}</linesPerBurst>
        <samplesPerBurst>{samples_per_burst}</samplesPerBurst>
        <burstList>
          <burst><azimuthTime>{b0_t}</azimuthTime><sensingTime>{b0_t}</sensingTime><byteOffset>0</byteOffset>
            <burstId>265046</burstId><firstValidSample>{fvs}</firstValidSample><lastValidSample>{lvs}</lastValidSample></burst>
          <burst><azimuthTime>{b1_t}</azimuthTime><sensingTime>{b1_t}</sensingTime><byteOffset>1</byteOffset>
            <burstId>265047</burstId><firstValidSample>{fvs}</firstValidSample><lastValidSample>{lvs}</lastValidSample></burst>
        </burstList>
      </swathTiming>
      <dopplerCentroid><dcEstimateList>
        <dcEstimate><azimuthTime>{b0_t}</azimuthTime><t0>{slant_t0}</t0><geometryDcPolynomial>0.0 0.0</geometryDcPolynomial><dataDcPolynomial>0.0 0.0</dataDcPolynomial></dcEstimate>
      </dcEstimateList></dopplerCentroid>
      <azimuthFmRate><azimuthFmRateList>
        <azimuthFmRate><azimuthTime>{b0_t}</azimuthTime><t0>{slant_t0}</t0><azimuthFmRatePolynomial>-2327.0 4.5e5</azimuthFmRatePolynomial></azimuthFmRate>
      </azimuthFmRateList></azimuthFmRate>
      <geolocationGrid><geolocationGridPointList></geolocationGridPointList></geolocationGrid>
    </product>
    """.encode("utf-8")
    return xml, sar.parse_s1_tops_xml(xml)


def test_radar_to_geo_roundtrip_flat_and_mountain_dem() -> None:
    _, swath = _make_synthetic_two_burst_swath(lines_per_burst=40, samples_per_burst=40, overlap_lines=10)
    ln = np.array([[5.0, 20.0, 35.0], [10.0, 25.0, 30.0]])
    sp = np.array([[2.0, 18.0, 38.0], [12.0, 22.0, 35.0]])

    # 1. Constant elevation round-trip
    geo_flat = sar.radar_to_geo(swath, 0, ln, sp, dem=120.0, tol_m=1e-4)
    rad_flat = sar.geo_to_radar(swath, geo_flat["lon_deg"], geo_flat["lat_deg"], geo_flat["height_m"], burst_idx=0)
    assert float(np.max(np.abs(rad_flat["line_in_burst"] - ln))) < 2e-4
    assert float(np.max(np.abs(rad_flat["sample"] - sp))) < 1e-5

    # 2. Steep 3,000 m mountain DEM centered on burst footprint
    c_geo = sar.radar_to_geo(swath, 0, np.array([20.0]), np.array([20.0]), dem=0.0)
    c_lon, c_lat = float(c_geo["lon_deg"][0]), float(c_geo["lat_deg"][0])
    dh, dw = 120, 120
    d_step = 0.002
    lon_min = c_lon - (dw // 2) * d_step
    lat_max = c_lat + (dh // 2) * d_step
    yy, xx = np.mgrid[0:dh, 0:dw]
    dem_arr = 3000.0 * np.exp(-(((xx - dw / 2) ** 2 + (yy - dh / 2) ** 2) / (2 * 14.0 ** 2)))
    dem_prod = sar.RasterProduct(
        array=dem_arr,
        transform=(lon_min, d_step, 0.0, lat_max, 0.0, -d_step),
        crs="EPSG:4326",
        units="m",
    )

    geo_mtn = sar.radar_to_geo(swath, 0, ln, sp, dem=dem_prod, tol_m=1e-4)
    rad_mtn = sar.geo_to_radar(swath, geo_mtn["lon_deg"], geo_mtn["lat_deg"], geo_mtn["height_m"], burst_idx=0)
    assert float(np.max(np.abs(rad_mtn["line_in_burst"] - ln))) < 2e-4
    assert float(np.max(np.abs(rad_mtn["sample"] - sp))) < 1e-5
    assert float(np.max(geo_mtn["height_m"])) > 500.0


def test_tops_deramp_resample_and_esd_exact_recovery() -> None:
    _, pri = _make_synthetic_two_burst_swath(lines_per_burst=80, samples_per_burst=48, overlap_lines=24)
    # Build two consecutive chirped TOPS bursts with a known azimuth misregistration
    rng = np.random.default_rng(123)
    for injected_shift_lines in (0.025, -0.018):
        burst_ifgs = []
        pri_slcs = []
        sec_slcs = []
        for bi in (0, 1):
            phi_b, _ = sar.compute_tops_deramp_phase(pri, bi, include_dc=True)
            base_phase = rng.uniform(-math.pi, math.pi, size=phi_b.shape)
            amp = 1.0 + 0.2 * rng.random(size=phi_b.shape)
            z_p = amp * np.exp(1j * (base_phase + phi_b))
            # Secondary shifted by -injected_shift_lines so sampling at +injected_shift_lines aligns it
            phi_shifted, _ = sar.compute_tops_deramp_phase(
                pri,
                bi,
                lines=np.arange(phi_b.shape[0], dtype=np.float64)[:, None] - injected_shift_lines,
                samples=np.arange(phi_b.shape[1], dtype=np.float64)[None, :],
                include_dc=True,
            )
            z_s = amp * np.exp(1j * (base_phase + phi_shifted))
            pri_slcs.append(z_p)
            sec_slcs.append(z_s)
            burst_ifgs.append(z_p * np.conj(z_s))

        esd = sar.estimate_esd_shift(
            burst_ifgs,
            pri,
            [0, 1],
            burst_coherences=[np.full_like(phi_b, 0.95), np.full_like(phi_b, 0.95)],
        )
        assert esd["overlap_pixels"] > 0
        assert esd["az_shift_lines"] == pytest.approx(injected_shift_lines, abs=0.001)

        # Verify applying esd_shift_lines to secondary eliminates burst-overlap phase jump
        corrected_ifgs = []
        for bi in (0, 1):
            phi_b, _ = sar.compute_tops_deramp_phase(pri, bi, include_dc=True)
            z_d = sar.deramp_burst(sec_slcs[bi], phi_b)
            rows = np.arange(phi_b.shape[0], dtype=np.float64)[:, None] + esd["az_shift_lines"]
            cols = np.arange(phi_b.shape[1], dtype=np.float64)[None, :]
            rr = np.broadcast_to(rows, phi_b.shape)
            cc = np.broadcast_to(cols, phi_b.shape)
            z_i = (
                ndimage.map_coordinates(z_d.real, [rr, cc], order=3, mode="nearest")
                + 1j * ndimage.map_coordinates(z_d.imag, [rr, cc], order=3, mode="nearest")
            )
            phi_t, _ = sar.compute_tops_deramp_phase(pri, bi, lines=rows, samples=cols, include_dc=True)
            z_s_corr = sar.reramp_burst(z_i, phi_t)
            corrected_ifgs.append(pri_slcs[bi] * np.conj(z_s_corr))

        esd_post = sar.estimate_esd_shift(
            corrected_ifgs,
            pri,
            [0, 1],
            burst_coherences=[np.full_like(phi_b, 0.95), np.full_like(phi_b, 0.95)],
        )
        assert abs(esd_post["pre_esd_phase_rad"]) < 0.02
        assert abs(esd_post["az_shift_lines"]) < 0.001


def test_tops_deburst_and_geocode_roundtrip() -> None:
    _, swath = _make_synthetic_two_burst_swath(lines_per_burst=80, samples_per_burst=60, overlap_lines=20)
    # Use a smooth phase field evaluated directly on each burst's true zero-Doppler eta
    b0, b1 = swath.bursts[0], swath.bursts[1]
    dt = swath.azimuth_time_interval_s
    t_ref = b0.azimuth_time_s
    b_arrays = []
    p_arrays = []
    for b in (b0, b1):
        eta = (b.azimuth_time_s + np.arange(b.lines_per_burst, dtype=np.float64) * dt)[:, None]
        cols = np.arange(b.samples_per_burst, dtype=np.float64)[None, :]
        phi_true = 0.04 * ((eta - t_ref) / dt) + 0.03 * cols
        b_arrays.append(np.exp(1j * phi_true))
        p_arrays.append(np.ones_like(phi_true))

    deb, grid = sar.deburst_tops(b_arrays, swath, [0, 1])
    assert len(grid.burst_cut_rows) == 1
    cut = grid.burst_cut_rows[0]
    seam_jump = np.abs(np.angle(deb[cut, :] * np.conj(deb[cut - 1, :])))
    assert float(np.max(np.abs(seam_jump - 0.04))) < 1e-4

    ifg_ml, coh_ml = sar.multilook_complex_interferogram(deb, np.ones(deb.shape), np.ones(deb.shape), rg_looks=4, az_looks=2)
    ml_grid = sar.DeburstGrid(
        eta_start_s=grid.eta_start_s,
        azimuth_time_interval_s=grid.azimuth_time_interval_s,
        slant_range_time_s=grid.slant_range_time_s,
        range_sampling_rate_hz=grid.range_sampling_rate_hz,
        sample_offset=grid.sample_offset,
        n_lines=ifg_ml.shape[0],
        n_samples=ifg_ml.shape[1],
        rg_looks=4,
        az_looks=2,
        burst_cut_rows=grid.burst_cut_rows,
    )
    assert float(np.nanmin(coh_ml)) > 0.97

    # Build a small WGS84 DEM grid centered on the stitched swath
    c_geo = sar.radar_to_geo(swath, 0, np.array([60.0]), np.array([30.0]), dem=0.0)
    c_lon, c_lat = float(c_geo["lon_deg"][0]), float(c_geo["lat_deg"][0])
    dh, dw = 60, 60
    d_step = 0.0005
    dem_prod = sar.RasterProduct(
        array=np.zeros((dh, dw), dtype=np.float64),
        transform=(c_lon - 30 * d_step, d_step, 0.0, c_lat + 30 * d_step, 0.0, -d_step),
        crs="EPSG:4326",
        units="m",
    )
    geo_prod = sar.geocode_tops(ifg_ml, swath, ml_grid, dem_prod, coherence=coh_ml, is_phase=True)
    assert geo_prod.units == "rad"
    assert geo_prod.metadata["engine"] == "sarlab-native-tops"
    assert int(np.sum(np.isfinite(geo_prod.array))) > 10
    assert float(np.nanmean(geo_prod.coherence)) > 0.97


def test_tops_interferogram_end_to_end_synthetic_safe(tmp_path: Path) -> None:
    xml_bytes, swath = _make_synthetic_two_burst_swath(lines_per_burst=40, samples_per_burst=40, overlap_lines=12)
    h_tot = 2 * 40
    w_tot = 40
    rng = np.random.default_rng(7)
    base_slc = (rng.normal(size=(h_tot, w_tot)) + 1j * rng.normal(size=(h_tot, w_tot))).astype(np.complex64)
    # Apply exact range-propagation phase so zero baseline yields near-zero differential phase
    c_geo = sar.radar_to_geo(swath, 0, np.array([30.0]), np.array([20.0]), dem=0.0)
    c_lon, c_lat = float(c_geo["lon_deg"][0]), float(c_geo["lat_deg"][0])
    d_step = 0.0005
    dem_tif = tmp_path / "dem.tif"
    with rasterio.open(
        dem_tif,
        "w",
        driver="GTiff",
        height=40,
        width=40,
        count=1,
        dtype="float32",
        crs="EPSG:4326",
        transform=from_origin(c_lon - 20 * d_step, c_lat + 20 * d_step, d_step, d_step),
    ) as dst:
        dst.write(np.zeros((40, 40), dtype=np.float32), 1)

    def _write_safe(name: str, slc_arr: np.ndarray) -> Path:
        safe = tmp_path / f"{name}.SAFE"
        (safe / "annotation").mkdir(parents=True)
        (safe / "measurement").mkdir(parents=True)
        (safe / "annotation" / "s1c-iw1-slc-vv-001.xml").write_bytes(xml_bytes)
        tf = from_origin(0.0, 0.0, 1.0, 1.0)
        with rasterio.open(
            safe / "measurement" / "s1c-iw1-slc-vv-001.tiff",
            "w",
            driver="GTiff",
            height=slc_arr.shape[0],
            width=slc_arr.shape[1],
            count=1,
            dtype="complex64",
            transform=tf,
        ) as dst:
            dst.write(slc_arr.astype(np.complex64), 1)
        return safe

    s1_safe = _write_safe("S1C_PRI", base_slc)
    s2_safe = _write_safe("S1C_SEC", base_slc)

    ifg = sar.tops_interferogram(
        s1_safe,
        s2_safe,
        dem_tif,
        subswath="IW1",
        polarization="VV",
        rg_looks=4,
        az_looks=2,
        apply_esd=True,
        geocode=True,
    )
    assert ifg.metadata["engine"] == "sarlab-native-tops"
    assert ifg.metadata["bursts_processed"] == [0, 1]
    assert np.any(np.isfinite(ifg.array))
    assert float(np.nanmax(np.abs(ifg.array))) < 1e-3

    # Verify fluent Graph operator dispatch
    g = (
        sar.Graph("tops_e2e")
        .add(
            "t",
            "S1-TOPS-Interferogram",
            primaryPath=str(s1_safe),
            secondaryPath=str(s2_safe),
            demPath=str(dem_tif),
            subswath="IW1",
            polarization="VV",
            rgLooks=4,
            azLooks=2,
        )
        .add("w", "Write", sources=["t"], fileName="tops_out")
    )
    assert g.validate() == []
    res = g.run(output_dir=tmp_path / "graph_out")
    assert res["status"] == "success"
    assert Path(res["outputs"][0]["path"]).is_file()


def test_tops_stack_end_to_end_multi_date_timeseries(tmp_path: Path) -> None:
    import h5py

    xml_bytes, swath = _make_synthetic_two_burst_swath(lines_per_burst=40, samples_per_burst=40, overlap_lines=12)
    h_tot, w_tot = 2 * 40, 40
    rng = np.random.default_rng(19)
    base_slc = (rng.normal(size=(h_tot, w_tot)) + 1j * rng.normal(size=(h_tot, w_tot))).astype(np.complex64)
    # Normalize amplitude so multilooking/coherence are crisp across all pixels
    base_slc = (base_slc / np.maximum(np.abs(base_slc), 1e-6)).astype(np.complex64)

    # Constant spatial LOS range-change rate -> linear phase progression on dates 0d, 12d, 24d
    # Wait: z_flat[i] * conj(z_flat[j]) has phase +(4*pi/wl)*(dR_j - dR_i),
    # so multiplying z_t by exp(-1j * phi_t) yields unwrapped phase +phi_t relative to date 0.
    wl_mm = swath.wavelength_m * 1000.0
    yy, xx = np.mgrid[0:40, 0:40]
    vel_mm_yr = np.full((40, 40), -36.5, dtype=np.float64)
    vel_mm_yr[12:28, 12:28] = -36.5  # uniform test ensures zero Goldstein distortion across tiny 40x40 grid

    c_geo = sar.radar_to_geo(swath, 0, np.array([30.0]), np.array([20.0]), dem=0.0)
    c_lon, c_lat = float(c_geo["lon_deg"][0]), float(c_geo["lat_deg"][0])
    d_step = 0.0005
    dem_tif = tmp_path / "dem_stack.tif"
    with rasterio.open(
        dem_tif,
        "w",
        driver="GTiff",
        height=40,
        width=40,
        count=1,
        dtype="float32",
        crs="EPSG:4326",
        transform=from_origin(c_lon - 20 * d_step, c_lat + 20 * d_step, d_step, d_step),
    ) as dst:
        dst.write(np.zeros((40, 40), dtype=np.float32), 1)

    def _write_epoch(name: str, days: float) -> Path:
        safe = tmp_path / f"{name}.SAFE"
        (safe / "annotation").mkdir(parents=True)
        (safe / "measurement").mkdir(parents=True)
        (safe / "annotation" / "s1c-iw1-slc-vv-001.xml").write_bytes(xml_bytes)
        d_mm = -36.5 * (days / 365.25)
        phi_t = (4.0 * math.pi / wl_mm) * d_mm
        arr = (base_slc * np.exp(-1j * phi_t)).astype(np.complex64)
        with rasterio.open(
            safe / "measurement" / "s1c-iw1-slc-vv-001.tiff",
            "w",
            driver="GTiff",
            height=arr.shape[0],
            width=arr.shape[1],
            count=1,
            dtype="complex64",
            transform=from_origin(0.0, 0.0, 1.0, 1.0),
        ) as dst:
            dst.write(arr, 1)
        return safe

    scenes = [
        _write_epoch("S1C_D0", 0.0),
        _write_epoch("S1C_D12", 12.0),
        _write_epoch("S1C_D24", 24.0),
    ]
    dates = ["2026-10-01", "2026-10-13", "2026-10-25"]
    ts = sar.tops_stack(
        scenes,
        dem_tif,
        dates=dates,
        subswath="IW1",
        polarization="VV",
        max_neighbors=2,
        rg_looks=4,
        az_looks=2,
        filter_alpha=0.25,
        apply_aps_filter=False,
        reference_point=None,
    )
    assert isinstance(ts, sar.TimeSeriesProduct)
    assert ts.shape == (3, 40, 40)
    assert ts.metadata["engine"] == "sarlab-native-tops-stack"
    assert ts.metadata["date_pairs"] == [[0, 1], [0, 2], [1, 2]]
    assert ts.metadata["loop_closure"] is not None
    assert ts.metadata["loop_closure"]["passed"] is True
    assert float(np.nanmax(np.abs(ts.displacement))) < 1e-2  # spatially uniform -> 0 relative to auto reference pixel

    # Save HDF5 and verify Graph dispatch
    h5_out = ts.save_hdf5(tmp_path / "stack.h5")
    with h5py.File(h5_out, "r") as hf:
        assert hf["timeseries"].shape == (3, 40, 40)
        assert hf["velocity"].shape == (40, 40)

    g = (
        sar.Graph("tops_stack_test")
        .add(
            "stk",
            "S1-TOPS-Stack",
            scenePaths=",".join(str(p) for p in scenes),
            dates=",".join(dates),
            demPath=str(dem_tif),
            subswath="IW1",
            polarization="VV",
            rgLooks=4,
            azLooks=2,
            applyApsFilter=False,
            outputHdf5=str(tmp_path / "graph_stack.h5"),
        )
        .add("w", "Write", sources=["stk"], fileName="stack_vel")
    )
    assert g.validate() == []
    res = g.run(output_dir=tmp_path / "graph_stack_out")
    assert res["status"] == "success"
    assert (tmp_path / "graph_stack.h5").is_file()
    assert Path(res["outputs"][0]["path"]).is_file()


def test_fetch_s1_orbit_cache_and_mocked_step_zip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import io as _io
    import zipfile

    eof_bytes, *_ = _make_circular_orbit_eof(t_step_s=10.0, count=6)
    eof_name = "S1C_OPER_AUX_POEORB_OPOD_20261114T070844_V20261023T225942_20261025T005942.EOF"
    zip_buf = _io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(eof_name, eof_bytes)
    zip_bytes = zip_buf.getvalue()

    calls: list[str] = []

    def fake_get(url: str, timeout_s: float = 30.0) -> bytes:
        calls.append(url)
        if url.endswith("/"):
            return f'<a href="{eof_name}.zip">{eof_name}.zip</a>'.encode("utf-8")
        if url.endswith(".zip"):
            return zip_bytes
        raise FileNotFoundError(url)

    monkeypatch.setattr("sarlab.orbit._http_get_bytes", fake_get)

    cache_dir = tmp_path / "orbits"
    p1 = sar.fetch_s1_orbit("Sentinel-1C", "2026-10-24T05:04:00Z", cache_dir=cache_dir)
    assert p1.is_file()
    assert p1.name == eof_name
    assert len(calls) == 2

    # Second lookup hits local cache with ZERO network calls
    calls.clear()
    p2 = sar.fetch_s1_orbit("S1C", "2026-10-24T05:04:00Z", cache_dir=cache_dir)
    assert p2 == p1
    assert calls == []

    # Month-boundary check (day 1 checks previous month too)
    p3_eof = "S1D_OPER_AUX_POEORB_OPOD_20261121T070000_V20261031T225942_20261102T005942.EOF"

    def fake_get_boundary(url: str, timeout_s: float = 30.0) -> bytes:
        calls.append(url)
        if "/2026/10/" in url and url.endswith("/"):
            return f'<a href="{p3_eof}">{p3_eof}</a>'.encode("utf-8")
        if url.endswith("/"):
            return b"<html></html>"
        if url.endswith(p3_eof):
            return eof_bytes
        raise FileNotFoundError(url)

    monkeypatch.setattr("sarlab.orbit._http_get_bytes", fake_get_boundary)
    p3 = sar.fetch_s1_orbit("S1D", "2026-11-01T05:00:00Z", cache_dir=cache_dir)
    assert p3.name == p3_eof
    assert any("/2026/10/" in u for u in calls)


def test_merge_tops_subswaths_eliminates_phase_seam() -> None:
    h, w = 48, 80
    yy, xx = np.mgrid[0:h, 0:w]
    true_phase = 0.04 * xx + 0.02 * yy
    tf = (14.8, 0.002, 0.0, 37.85, 0.0, -0.002)

    p1_arr = np.full((h, w), np.nan, dtype=np.float64)
    p2_arr = np.full((h, w), np.nan, dtype=np.float64)
    c1_arr = np.full((h, w), np.nan, dtype=np.float64)
    c2_arr = np.full((h, w), np.nan, dtype=np.float64)

    # Subswath IW1 covers cols 0..48; IW2 covers cols 32..80 with a +0.85 rad inter-swath offset
    p1_arr[:, :48] = np.angle(np.exp(1j * true_phase[:, :48]))
    c1_arr[:, :48] = 0.88
    p2_arr[:, 32:] = np.angle(np.exp(1j * (true_phase[:, 32:] + 0.85)))
    c2_arr[:, 32:] = 0.90

    iw1 = sar.RasterProduct(array=p1_arr, coherence=c1_arr, transform=tf, crs="EPSG:4326", units="rad", s1_metadata={"subswath": "IW1"})
    iw2 = sar.RasterProduct(array=p2_arr, coherence=c2_arr, transform=tf, crs="EPSG:4326", units="rad", s1_metadata={"subswath": "IW2"})
    merged = sar.merge_tops_subswaths([iw1, iw2], align_phase_offset=True, feather_px=10)

    assert merged.metadata["subswaths_merged"] == ["IW1", "IW2"]
    assert merged.metadata["subswath_phase_offsets_rad"][1] == pytest.approx(-0.85, abs=0.01)
    assert np.all(np.isfinite(merged.array))
    err = np.angle(np.exp(1j * (merged.array - true_phase)))
    assert float(np.max(np.abs(err))) < 0.01


def test_tops_interferogram_and_stack_multi_subswath_auto(tmp_path: Path) -> None:
    xml_iw1, sw1 = _make_synthetic_two_burst_swath(lines_per_burst=40, samples_per_burst=40, overlap_lines=12)
    xml_iw2 = xml_iw1.replace(b"<swath>IW1</swath>", b"<swath>IW2</swath>")
    h_tot, w_tot = 80, 40
    rng = np.random.default_rng(31)
    base = (rng.normal(size=(h_tot, w_tot)) + 1j * rng.normal(size=(h_tot, w_tot))).astype(np.complex64)
    base = (base / np.maximum(np.abs(base), 1e-6)).astype(np.complex64)

    c_geo = sar.radar_to_geo(sw1, 0, np.array([30.0]), np.array([20.0]), dem=0.0)
    c_lon, c_lat = float(c_geo["lon_deg"][0]), float(c_geo["lat_deg"][0])
    d_step = 0.0005
    dem_tif = tmp_path / "dem_multi.tif"
    with rasterio.open(
        dem_tif,
        "w",
        driver="GTiff",
        height=40,
        width=40,
        count=1,
        dtype="float32",
        crs="EPSG:4326",
        transform=from_origin(c_lon - 20 * d_step, c_lat + 20 * d_step, d_step, d_step),
    ) as dst:
        dst.write(np.zeros((40, 40), dtype=np.float32), 1)

    def _write_dual_safe(name: str) -> Path:
        safe = tmp_path / f"{name}.SAFE"
        (safe / "annotation").mkdir(parents=True)
        (safe / "measurement").mkdir(parents=True)
        for sw_l, xbytes in (("iw1", xml_iw1), ("iw2", xml_iw2)):
            (safe / "annotation" / f"s1c-{sw_l}-slc-vv-001.xml").write_bytes(xbytes)
            with rasterio.open(
                safe / "measurement" / f"s1c-{sw_l}-slc-vv-001.tiff",
                "w",
                driver="GTiff",
                height=h_tot,
                width=w_tot,
                count=1,
                dtype="complex64",
                transform=from_origin(0.0, 0.0, 1.0, 1.0),
            ) as dst:
                dst.write(base, 1)
        return safe

    s0 = _write_dual_safe("S1C_M0")
    s1 = _write_dual_safe("S1C_M1")
    assert sar.discover_s1_subswaths(s0) == ["IW1", "IW2"]

    ifg_m = sar.tops_interferogram(s0, s1, dem_tif, subswath="AUTO", rg_looks=4, az_looks=2, device="cpu")
    assert ifg_m.metadata["subswaths_merged"] == ["IW1", "IW2"]
    assert np.any(np.isfinite(ifg_m.array))

    ts_m = sar.tops_stack(
        [s0, s1],
        dem_tif,
        dates=["2026-10-01", "2026-10-13"],
        subswath="IW1,IW2",
        rg_looks=4,
        az_looks=2,
        apply_aps_filter=False,
        device="cpu",
    )
    assert ts_m.metadata["subswaths_merged"] == ["IW1", "IW2"]
    assert ts_m.shape == (2, 40, 40)


def test_tops_device_cpu_auto_and_cuda_guard() -> None:
    _, swath = _make_synthetic_two_burst_swath(lines_per_burst=40, samples_per_burst=40, overlap_lines=10)
    ln = np.array([10.0, 20.0])
    sp = np.array([5.0, 25.0])
    g_cpu = sar.radar_to_geo(swath, 0, ln, sp, dem=100.0, device="cpu")
    g_auto = sar.radar_to_geo(swath, 0, ln, sp, dem=100.0, device="auto")
    assert np.allclose(g_cpu["lon_deg"], g_auto["lon_deg"], atol=1e-9)
    assert np.allclose(g_cpu["lat_deg"], g_auto["lat_deg"], atol=1e-9)

    if not sar.gpu_info()["cuda_available"]:
        with pytest.raises(RuntimeError, match="CUDA"):
            sar.radar_to_geo(swath, 0, ln, sp, dem=100.0, device="cuda")
        with pytest.raises(RuntimeError, match="CUDA"):
            sar.geo_to_radar(swath, g_cpu["lon_deg"], g_cpu["lat_deg"], g_cpu["height_m"], device="cuda")


def test_pytorch_float64_tops_kernels_match_numpy() -> None:
    torch = pytest.importorskip("torch")
    assert torch is not None
    from rasterio.transform import Affine
    from sarlab.gpu import geo_to_radar_cuda, radar_to_geo_cuda

    _, swath = _make_synthetic_two_burst_swath(lines_per_burst=40, samples_per_burst=40, overlap_lines=10)
    ln = np.array([5.0, 15.0, 20.0, 30.0, 35.0])
    sp = np.array([4.0, 12.0, 20.0, 28.0, 36.0])

    # Build a steep 3,000 m mountain DEM centered on burst 0
    c_geo = sar.radar_to_geo(swath, 0, np.array([20.0]), np.array([20.0]), dem=0.0, device="cpu")
    c_lon, c_lat = float(c_geo["lon_deg"][0]), float(c_geo["lat_deg"][0])
    dh, dw = 100, 100
    d_step = 0.002
    lon_min = c_lon - (dw // 2) * d_step
    lat_max = c_lat + (dh // 2) * d_step
    yy, xx = np.mgrid[0:dh, 0:dw]
    # Steep 3,500 m volcano slope (~35 deg foreshortening) to stress-test Newton-bisection
    dem_arr = 3500.0 * np.exp(-(((xx - dw / 2) ** 2 + (yy - dh / 2) ** 2) / (2 * 6.0 ** 2)))
    tf = (lon_min, d_step, 0.0, lat_max, 0.0, -d_step)
    dem_prod = sar.RasterProduct(array=dem_arr, transform=tf, crs="EPSG:4326", units="m")

    # 1. radar_to_geo_cuda (running exact PyTorch float64 kernel on CPU) vs NumPy CPU
    np_geo = sar.radar_to_geo(swath, 0, ln, sp, dem=dem_prod, tol_m=1e-4, device="cpu")
    eta_f = swath.bursts[0].azimuth_time_s + ln * swath.azimuth_time_interval_s
    sr_all = 0.5 * sar.SPEED_OF_LIGHT_M_S * (swath.slant_range_time_s + sp / swath.range_sampling_rate_hz)
    pos_u, vel_u = sar.interpolate_orbit_hermite(swath.orbit, eta_f)
    v_hat = vel_u / np.linalg.norm(vel_u, axis=1, keepdims=True)
    n_hat = -pos_u / np.linalg.norm(pos_u, axis=1, keepdims=True)
    n_perp = n_hat - np.sum(n_hat * v_hat, axis=1, keepdims=True) * v_hat
    n_perp /= np.linalg.norm(n_perp, axis=1, keepdims=True)
    c_perp = np.cross(n_perp, v_hat)
    inv = ~Affine.from_gdal(*tf)
    inv_t = (float(inv.a), float(inv.b), float(inv.c), float(inv.d), float(inv.e), float(inv.f))

    lon_pt, lat_pt, h_pt, xyz_pt = radar_to_geo_cuda(
        pos_u,
        n_perp,
        c_perp,
        np.arange(ln.size, dtype=np.int64),
        sr_all,
        dem_arr,
        inv_t,
        re_init=6371000.0,
        default_h=0.0,
        geoid_offset_m=0.0,
        max_iter=40,
        tol_m=1e-4,
        torch_device="cpu",
    )
    from sarlab.tops_geometry import _sample_dem_llh

    assert float(np.max(np.abs(np_geo["height_m"] - _sample_dem_llh(dem_prod, np_geo["lon_deg"], np_geo["lat_deg"])))) < 1e-3
    assert float(np.max(np.abs(h_pt - _sample_dem_llh(dem_prod, lon_pt, lat_pt)))) < 1e-3
    assert float(np.max(np.abs(lon_pt - np_geo["lon_deg"]))) < 1e-9
    assert float(np.max(np.abs(lat_pt - np_geo["lat_deg"]))) < 1e-9
    assert float(np.max(np.abs(h_pt - np_geo["height_m"]))) < 1e-4
    assert float(np.max(np.linalg.norm(xyz_pt - np_geo["ecef_xyz"], axis=1))) < 1e-4

    # 2. geo_to_radar_cuda (running exact PyTorch float64 kernel on CPU) vs NumPy CPU
    np_rad = sar.geo_to_radar(swath, lon_pt, lat_pt, h_pt, burst_idx=0, device="cpu")
    p_tgt = sar.llh_to_ecef(lon_pt, lat_pt, h_pt)
    t_orb = swath.orbit.times_s
    eta_init = np.full(ln.size, swath.bursts[0].mid_azimuth_time_s(swath.azimuth_time_interval_s))
    eta_pt, pos_pt = geo_to_radar_cuda(
        t_orb,
        swath.orbit.positions,
        swath.orbit.velocities,
        p_tgt,
        eta_init,
        float(t_orb[0]),
        float(t_orb[-1]),
        max_iter=10,
        tol_s=1e-9,
        torch_device="cpu",
    )
    assert float(np.max(np.abs(eta_pt - np_rad["azimuth_time_s"]))) < 1e-9
    np_pos_check, _ = sar.interpolate_orbit_hermite(swath.orbit, np_rad["azimuth_time_s"])
    assert float(np.max(np.linalg.norm(pos_pt - np_pos_check, axis=1))) < 1e-4


def test_esd_never_aliases_to_2pi_sidelobe() -> None:
    _, pri = _make_synthetic_two_burst_swath(lines_per_burst=80, samples_per_burst=48, overlap_lines=24)
    rng = np.random.default_rng(77)
    injected_shift = 0.031
    burst_ifgs = []
    cohs = []
    for bi in (0, 1):
        phi_b, _ = sar.compute_tops_deramp_phase(pri, bi, include_dc=True)
        base_p = rng.uniform(-math.pi, math.pi, size=phi_b.shape)
        phi_s, _ = sar.compute_tops_deramp_phase(
            pri,
            bi,
            lines=np.arange(phi_b.shape[0], dtype=np.float64)[:, None] - injected_shift,
            samples=np.arange(phi_b.shape[1], dtype=np.float64)[None, :],
            include_dc=True,
        )
        noise = rng.normal(0.0, 0.15, size=phi_b.shape)
        burst_ifgs.append(np.exp(1j * (base_p + phi_b)) * np.conj(np.exp(1j * (base_p + phi_s + noise))))
        cohs.append(np.full_like(phi_b, 0.85))

    # Pass max_shift_lines=0.25 (> 2x the ESD 2*pi period) to verify principal-branch lock
    esd = sar.estimate_esd_shift(burst_ifgs, pri, [0, 1], burst_coherences=cohs, max_shift_lines=0.25)
    assert esd["az_shift_lines"] == pytest.approx(injected_shift, abs=0.002)






