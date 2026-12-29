"""Clean-room Level-1 Sentinel-1 IW TOPS InSAR & Geocoding pipeline (Apache-2.0).

Implements the published ESA Miranda (2017) and Yague-Martinez et al. (2016) TOPS
interferometric processing algorithms purely in NumPy/SciPy/Rasterio (zero Java,
zero SNAP):
  - Windowed SAFE / SAFE.zip burst reading with ESA valid-sample masking
  - Burst matching by ESA burstId or zero-Doppler proximity
  - Exact deramp -> cubic/spline resample -> reramp TOPS back-geocoding
  - Orbital + topographic reference phase removal
  - Enhanced Spectral Diversity (ESD) CRLB-weighted 1-D periodogram estimation
  - Continuous zero-Doppler burst stitching (Deburst)
  - Complex interferogram multilooking & exact normalized coherence
  - Range-Doppler DEM geocoding onto WGS84 or projected CRS grids
"""

from __future__ import annotations

import math
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates, uniform_filter
from scipy.optimize import minimize_scalar

from .io import read as read_raster
from .orbit import fetch_s1_orbit, interpolate_orbit_hermite, parse_poeorb_eof
from .tops_geometry import (
    S1TopsSwath,
    _nearest_dc_poly,
    _nearest_fm_rate,
    compute_tops_deramp_phase,
    deramp_burst,
    geo_to_radar,
    parse_s1_tops_xml,
    radar_to_geo,
    reramp_burst,
)
from .types import RasterProduct, TimeSeriesProduct, array_stats


@dataclass(frozen=True)
class DeburstGrid:
    """Zero-Doppler timing & sampling descriptor for a debursted/multilooked subswath."""

    eta_start_s: float
    azimuth_time_interval_s: float
    slant_range_time_s: float
    range_sampling_rate_hz: float
    sample_offset: int
    n_lines: int
    n_samples: int
    rg_looks: int = 1
    az_looks: int = 1
    burst_cut_rows: Tuple[int, ...] = ()


def open_s1_tops_safe(
    safe_or_zip: Union[str, Path, Tuple[Union[bytes, str, Path], str]],
    subswath: str = "IW1",
    polarization: str = "VV",
    orbit_eof: Optional[Union[str, Path, bytes]] = None,
) -> Tuple[S1TopsSwath, str]:
    """Open a Sentinel-1 IW TOPS SLC product and return ``(S1TopsSwath, meas_gdal_path)``.

    Accepts a local ``.SAFE`` directory, a local ``.SAFE.zip`` archive, or an
    explicit ``(annotation_xml_source, measurement_tiff_path)`` tuple.
    """
    sw = subswath.lower()
    pol = polarization.lower()

    if isinstance(safe_or_zip, tuple) and len(safe_or_zip) == 2:
        xml_src, meas_path = safe_or_zip
        swath = parse_s1_tops_xml(xml_src)
        meas_gdal = str(meas_path)
    else:
        path = Path(safe_or_zip).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"Sentinel-1 product not found: {path}")

        if path.is_dir():
            ann_dir = path / "annotation"
            meas_dir = path / "measurement"
            ann_xmls = sorted(ann_dir.glob("*.xml")) if ann_dir.is_dir() else []
            tiffs = sorted(meas_dir.glob("*.tif*")) if meas_dir.is_dir() else []
            if not ann_xmls or not tiffs:
                raise ValueError(f"SAFE directory '{path.name}' missing annotation XML or measurement TIFF.")
            chosen_ann = next(
                (p for p in ann_xmls if sw in p.name.lower() and pol in p.name.lower()),
                next((p for p in ann_xmls if sw in p.name.lower()), ann_xmls[0]),
            )
            chosen_tif = next(
                (p for p in tiffs if sw in p.name.lower() and pol in p.name.lower()),
                next((p for p in tiffs if sw in p.name.lower()), tiffs[0]),
            )
            swath = parse_s1_tops_xml(chosen_ann)
            meas_gdal = str(chosen_tif)
        elif zipfile.is_zipfile(path):
            with zipfile.ZipFile(path, "r") as zf:
                names = zf.namelist()
                ann_xmls = [
                    n for n in names
                    if "annotation/" in n.lower() and "calibration/" not in n.lower() and n.lower().endswith(".xml")
                ]
                tiffs = [
                    n for n in names
                    if "measurement/" in n.lower() and n.lower().endswith((".tiff", ".tif"))
                ]
                if not ann_xmls or not tiffs:
                    raise ValueError(f"SAFE archive '{path.name}' missing annotation XML or measurement TIFF.")
                chosen_ann = next(
                    (n for n in ann_xmls if sw in n.lower() and pol in n.lower()),
                    next((n for n in ann_xmls if sw in n.lower()), ann_xmls[0]),
                )
                chosen_tif = next(
                    (n for n in tiffs if sw in n.lower() and pol in n.lower()),
                    next((n for n in tiffs if sw in n.lower()), tiffs[0]),
                )
                swath = parse_s1_tops_xml(zf.read(chosen_ann))
                meas_gdal = f"/vsizip/{path}/{chosen_tif}"
        else:
            raise ValueError(f"Unsupported Sentinel-1 product format: {path}")

    if orbit_eof is not None:
        swath = swath.with_orbit(parse_poeorb_eof(orbit_eof))
    return swath, meas_gdal


def _burst_valid_mask(
    burst_info: Any,
    n_lines: int,
    c0: int,
    width: int,
) -> np.ndarray:
    """Return boolean valid-sample mask ``(n_lines, width)`` for a burst slice."""
    fvs = np.asarray(burst_info.first_valid_sample, dtype=np.int32)
    lvs = np.asarray(burst_info.last_valid_sample, dtype=np.int32)
    if fvs.size == 0 or lvs.size == 0:
        return np.ones((n_lines, width), dtype=bool)
    cols = (np.arange(width, dtype=np.int32) + int(c0))[None, :]
    f = fvs[:n_lines, None]
    l = lvs[:n_lines, None]
    return (f >= 0) & (l >= f) & (cols >= f) & (cols <= l)


def read_s1_burst(
    meas_source: Union[str, Path, np.ndarray],
    swath: S1TopsSwath,
    burst_idx: int,
    *,
    col_range: Optional[Tuple[int, int]] = None,
    mask_invalid: bool = True,
) -> np.ndarray:
    """Read a single Sentinel-1 TOPS SLC burst via windowed rasterio I/O."""
    b = swath.bursts[burst_idx]
    lpb = swath.lines_per_burst
    spb = swath.samples_per_burst
    if col_range is not None:
        c0 = max(0, min(spb, int(col_range[0])))
        c1 = max(c0 + 1, min(spb, int(col_range[1])))
    else:
        c0, c1 = 0, spb
    width = c1 - c0

    if isinstance(meas_source, np.ndarray):
        r0 = burst_idx * lpb
        if meas_source.shape[0] == lpb:
            arr = meas_source[:, c0:c1] if meas_source.shape[1] == spb else meas_source
        else:
            arr = meas_source[r0 : r0 + lpb, c0:c1]
        data = np.asarray(arr, dtype=np.complex128).copy()
    else:
        import rasterio
        from rasterio.windows import Window

        win = Window(c0, burst_idx * lpb, width, lpb)
        with rasterio.open(str(meas_source)) as src:
            raw = src.read(1, window=win)
        data = np.asarray(raw, dtype=np.complex128)

    if mask_invalid and data.shape == (lpb, width):
        valid = _burst_valid_mask(b, lpb, c0, width)
        data[~valid] = 0.0 + 0.0j
    return data


def _burst_bbox(swath: S1TopsSwath, burst_idx: int) -> Tuple[float, float, float, float]:
    """Estimate geographic bounding box ``(west, south, east, north)`` for one burst."""
    b = swath.bursts[burst_idx]
    r0 = max(0, b.first_valid_line)
    r1 = max(r0, b.last_valid_line)
    c0 = 0
    c1 = max(0, b.samples_per_burst - 1)
    # Try fast corner Range-Doppler solution (only 4 points!)
    res = radar_to_geo(
        swath,
        burst_idx,
        np.array([r0, r0, r1, r1], dtype=np.float64),
        np.array([c0, c1, c0, c1], dtype=np.float64),
        dem=0.0,
        max_iter=6,
    )
    lons = res["lon_deg"]
    lats = res["lat_deg"]
    return (float(np.min(lons)), float(np.min(lats)), float(np.max(lons)), float(np.max(lats)))


def match_tops_bursts(
    primary: S1TopsSwath,
    secondary: S1TopsSwath,
    bounds: Optional[Tuple[float, float, float, float]] = None,
) -> List[Tuple[int, int]]:
    """Match primary and secondary TOPS bursts by ESA ``burstId`` or ground overlap."""
    sec_by_id = {
        b.burst_id: b.index
        for b in secondary.bursts
        if b.burst_id is not None
    }
    pairs: List[Tuple[int, int]] = []
    if sec_by_id and any(b.burst_id is not None for b in primary.bursts):
        for bp in primary.bursts:
            if bp.burst_id is not None and bp.burst_id in sec_by_id:
                pairs.append((bp.index, sec_by_id[bp.burst_id]))

    if not pairs:
        # Fallback: match each primary burst center to closest secondary burst mid-azimuth
        mid_c = 0.5 * (primary.samples_per_burst - 1)
        for bp in primary.bursts:
            mid_r = 0.5 * (bp.first_valid_line + bp.last_valid_line)
            geo = radar_to_geo(primary, bp.index, np.array([mid_r]), np.array([mid_c]), dem=0.0, max_iter=6)
            rad_s = geo_to_radar(secondary, geo["lon_deg"], geo["lat_deg"], np.array([0.0]))
            eta_s = float(rad_s["azimuth_time_s"][0])
            best = min(
                secondary.bursts,
                key=lambda bs: abs(bs.mid_azimuth_time_s(secondary.azimuth_time_interval_s) - eta_s),
            )
            if abs(best.mid_azimuth_time_s(secondary.azimuth_time_interval_s) - eta_s) < 2.0:
                pairs.append((bp.index, best.index))

    if bounds is not None and pairs:
        west, south, east, north = (float(v) for v in bounds)
        filtered: List[Tuple[int, int]] = []
        for pi, si in pairs:
            bw, bs, be, bn = _burst_bbox(primary, pi)
            if be >= west and bw <= east and bn >= south and bs <= north:
                filtered.append((pi, si))
        pairs = filtered

    return pairs


def _compute_burst_inst_freq(
    swath: S1TopsSwath,
    burst_idx: int,
    eta_s: np.ndarray,
    tau_s: np.ndarray,
) -> Tuple[np.ndarray, float]:
    """Compute exact instantaneous azimuth frequency ``f_inst(eta, tau)`` (Hz) and ``k_t`` mid."""
    b = swath.bursts[burst_idx]
    eta_mid = b.mid_azimuth_time_s(swath.azimuth_time_interval_s)
    _pos, vel = interpolate_orbit_hermite(swath.orbit, np.array([eta_mid]))
    v_s = float(np.linalg.norm(vel[0]))
    k_psi = math.radians(swath.azimuth_steering_rate_deg_s)
    k_s = (2.0 * v_s / swath.wavelength_m) * k_psi

    fm_poly = _nearest_fm_rate(swath, eta_mid)
    k_a = fm_poly.eval_hz_s(tau_s)
    denom = k_a - k_s
    k_t = (k_a * k_s) / np.where(np.abs(denom) > 1e-6, denom, -1.0)

    dc_poly = _nearest_dc_poly(swath, eta_mid)
    f_dc = dc_poly.eval_hz(tau_s, use_data=False)
    eta_ref = eta_mid - f_dc / np.where(np.abs(k_a) > 1e-6, k_a, -1.0)
    f_inst = k_t * (eta_s - eta_ref) + f_dc
    return f_inst, float(np.mean(k_t))


def _coerce_dem(dem: Any) -> Any:
    if isinstance(dem, (str, Path)):
        return read_raster(dem)
    return dem


def resample_tops_burst(
    secondary_slc: np.ndarray,
    primary: S1TopsSwath,
    secondary: S1TopsSwath,
    primary_burst: int,
    secondary_burst: int,
    dem: Any,
    *,
    esd_shift_lines: float = 0.0,
    col_range: Optional[Tuple[int, int]] = None,
    sec_col_offset: int = 0,
    spline_order: int = 3,
    geoid_offset_m: float = 0.0,
    primary_geo_cache: Optional[Dict[str, np.ndarray]] = None,
    device: str = "auto",
) -> Dict[str, Any]:
    """Back-geocode and resample a secondary TOPS burst onto the primary burst grid.

    Uses exact Miranda (2017) deramp -> 2-D complex spline interpolation -> reramp
    at the exact fractional secondary azimuth/range coordinates, returning the
    resampled secondary burst and the exact orbital + topographic reference phase.
    """
    bp = primary.bursts[primary_burst]
    bs = secondary.bursts[secondary_burst]
    n_lines_p = bp.lines_per_burst
    if col_range is not None:
        c0 = max(0, min(bp.samples_per_burst, int(col_range[0])))
        c1 = max(c0 + 1, min(bp.samples_per_burst, int(col_range[1])))
    else:
        c0, c1 = 0, bp.samples_per_burst
    n_cols_p = c1 - c0

    if primary_geo_cache is not None:
        geo = primary_geo_cache
    else:
        dem_obj = _coerce_dem(dem)
        lines_p = np.arange(n_lines_p, dtype=np.float64)[:, None]
        samples_p = np.arange(c0, c1, dtype=np.float64)[None, :]
        geo = radar_to_geo(
            primary,
            primary_burst,
            lines_p,
            samples_p,
            dem=dem_obj,
            geoid_offset_m=geoid_offset_m,
            device=device,
        )

    lines_p_eta = bp.azimuth_time_s + np.arange(n_lines_p, dtype=np.float64)[:, None] * primary.azimuth_time_interval_s
    eta_shift = bs.mid_azimuth_time_s(secondary.azimuth_time_interval_s) - bp.mid_azimuth_time_s(primary.azimuth_time_interval_s)
    eta_init_sec = np.broadcast_to(lines_p_eta + eta_shift, (n_lines_p, n_cols_p))
    sec_rad = geo_to_radar(
        secondary,
        geo["lon_deg"],
        geo["lat_deg"],
        geo["height_m"],
        burst_idx=secondary_burst,
        eta_init=eta_init_sec,
        device=device,
    )
    sec_line = sec_rad["line_in_burst"]
    sec_sample = sec_rad["sample"]
    r_diff = sec_rad["slant_range_m"] - geo["slant_range_m"]
    topo_phase_rad = -(4.0 * math.pi / primary.wavelength_m) * r_diff

    # Deramp secondary burst on its true native (global) sample indices
    sec_arr = np.asarray(secondary_slc, dtype=np.complex128)
    s_h, s_w = sec_arr.shape
    sec_lines_grid = np.arange(s_h, dtype=np.float64)[:, None]
    sec_samples_grid = (np.arange(s_w, dtype=np.float64) + float(sec_col_offset))[None, :]
    phi_sec_grid, deramp_params = compute_tops_deramp_phase(
        secondary,
        secondary_burst,
        lines=sec_lines_grid,
        samples=sec_samples_grid,
        include_dc=True,
    )
    z_deramp = deramp_burst(sec_arr, phi_sec_grid)

    # Shift target secondary azimuth line by ESD refinement
    target_line = sec_line + float(esd_shift_lines)
    local_col = sec_sample - float(sec_col_offset)

    # Separate Re/Im spline interpolation of baseband deramped SLC
    safe_r = np.where(np.isfinite(target_line), target_line, -10.0)
    safe_c = np.where(np.isfinite(local_col), local_col, -10.0)
    re_i = map_coordinates(z_deramp.real, [safe_r, safe_c], order=spline_order, mode="constant", cval=0.0)
    im_i = map_coordinates(z_deramp.imag, [safe_r, safe_c], order=spline_order, mode="constant", cval=0.0)
    z_interp = re_i + 1j * im_i

    # Reramp at exact fractional secondary coordinates (target_line, sec_sample)
    phi_sec_tgt, _ = compute_tops_deramp_phase(
        secondary,
        secondary_burst,
        lines=np.where(np.isfinite(target_line), target_line, 0.0),
        samples=np.where(np.isfinite(sec_sample), sec_sample, 0.0),
        include_dc=True,
    )
    z_resamp = reramp_burst(z_interp, phi_sec_tgt)

    # Validity check against secondary array bounds and secondary burst valid-sample mask
    in_arr = (
        np.isfinite(target_line)
        & np.isfinite(local_col)
        & (target_line >= 0.0)
        & (target_line <= float(s_h - 1))
        & (local_col >= 0.0)
        & (local_col <= float(s_w - 1))
    )
    fvs = np.asarray(bs.first_valid_sample, dtype=np.int32)
    lvs = np.asarray(bs.last_valid_sample, dtype=np.int32)
    if fvs.size == bs.lines_per_burst and lvs.size == bs.lines_per_burst:
        r_near = np.clip(np.round(np.where(in_arr, target_line, 0.0)).astype(np.int32), 0, bs.lines_per_burst - 1)
        f_lim = fvs[r_near]
        l_lim = lvs[r_near]
        valid_sec = (f_lim >= 0) & (l_lim >= f_lim) & (sec_sample >= f_lim) & (sec_sample <= l_lim)
        valid_mask = in_arr & valid_sec
    else:
        valid_mask = in_arr

    # Also enforce primary burst valid mask
    pri_valid = _burst_valid_mask(bp, n_lines_p, c0, n_cols_p)
    valid_mask = valid_mask & pri_valid
    z_resamp[~valid_mask] = 0.0 + 0.0j

    return {
        "secondary_resampled": z_resamp,
        "topo_phase_rad": topo_phase_rad,
        "sec_line": sec_line,
        "sec_sample": sec_sample,
        "valid_mask": valid_mask,
        "primary_geo_cache": geo,
        "deramp_params": deramp_params,
    }


def _boxcar_coherence(ifg: np.ndarray, win: int = 5) -> np.ndarray:
    mag = np.abs(ifg)
    num_re = uniform_filter(ifg.real, size=win, mode="nearest")
    num_im = uniform_filter(ifg.imag, size=win, mode="nearest")
    den = uniform_filter(mag, size=win, mode="nearest")
    return np.hypot(num_re, num_im) / np.maximum(den, 1e-12)


def estimate_esd_shift(
    burst_ifgs: Sequence[np.ndarray],
    primary: S1TopsSwath,
    burst_indices: Sequence[int],
    *,
    burst_coherences: Optional[Sequence[np.ndarray]] = None,
    coherence_threshold: float = 0.5,
    col_range: Optional[Tuple[int, int]] = None,
    max_shift_lines: float = 0.05,
) -> Dict[str, Any]:
    """Estimate sub-millipixel constant azimuth misregistration via TOPS ESD.

    Solves the CRLB-weighted 1-D periodogram maximization (Yague-Martinez et al. 2016)
    over double-difference overlap interferograms ``I_k * conj(I_{k+1})``.
    """
    dt = float(primary.azimuth_time_interval_s)
    max_dt_s = float(max_shift_lines) * dt

    # Compute approximate ground along-track speed for shift reporting in mm
    mid_eta = float(
        0.5 * (
            primary.bursts[burst_indices[0]].azimuth_time_s
            + primary.bursts[burst_indices[-1]].azimuth_time_s
        )
    )
    pos_m, vel_m = interpolate_orbit_hermite(primary.orbit, np.array([mid_eta]))
    v_ground_m_s = float(np.linalg.norm(vel_m[0])) * (6371000.0 / max(float(np.linalg.norm(pos_m[0])), 1.0))

    all_z: List[np.ndarray] = []
    all_df: List[np.ndarray] = []
    all_w: List[np.ndarray] = []
    per_overlap: List[Dict[str, Any]] = []

    for i in range(len(burst_indices) - 1):
        bi_k = int(burst_indices[i])
        bi_k1 = int(burst_indices[i + 1])
        if bi_k1 != bi_k + 1:
            continue

        bk = primary.bursts[bi_k]
        bk1 = primary.bursts[bi_k1]
        ik = np.asarray(burst_ifgs[i], dtype=np.complex128)
        ik1 = np.asarray(burst_ifgs[i + 1], dtype=np.complex128)
        n_cols = ik.shape[1]
        c0 = int(col_range[0]) if col_range is not None else 0
        cols_global = (np.arange(n_cols, dtype=np.float64) + float(c0))[None, :]
        tau_s = primary.slant_range_time_s + cols_global / primary.range_sampling_rate_hz

        # Map valid lines of burst k+1 into burst k line coordinates at identical zero-Doppler eta
        line_offset = (bk1.azimuth_time_s - bk.azimuth_time_s) / dt
        l_k1_all = np.arange(bk1.first_valid_line, bk1.last_valid_line + 1, dtype=np.float64)
        l_k_all = l_k1_all + line_offset
        ovl_keep = (l_k_all >= float(bk.first_valid_line)) & (l_k_all <= float(bk.last_valid_line))
        l_k1 = l_k1_all[ovl_keep]
        l_k = l_k_all[ovl_keep]
        if l_k1.size == 0:
            continue

        # Interpolate burst k interferogram onto exact matching zero-Doppler lines l_k
        cc_grid = np.arange(n_cols, dtype=np.float64)[None, :]
        rr_k = np.broadcast_to(l_k[:, None], (l_k.size, n_cols))
        cc_b = np.broadcast_to(cc_grid, (l_k.size, n_cols))
        ik_re = map_coordinates(ik.real, [rr_k, cc_b], order=1, mode="constant", cval=0.0)
        ik_im = map_coordinates(ik.imag, [rr_k, cc_b], order=1, mode="constant", cval=0.0)
        ik_ovl = ik_re + 1j * ik_im

        l_k1_int = np.round(l_k1).astype(np.int32)
        ik1_ovl = ik1[l_k1_int, :]

        # Double-difference interferogram (cancels topo, deformation, atmosphere, ionosphere)
        i_esd = ik_ovl * np.conj(ik1_ovl)
        abs_esd = np.abs(i_esd)

        if burst_coherences is not None:
            ck = map_coordinates(np.asarray(burst_coherences[i], dtype=np.float64), [rr_k, cc_b], order=1, mode="constant", cval=0.0)
            ck1 = np.asarray(burst_coherences[i + 1], dtype=np.float64)[l_k1_int, :]
            coh = np.minimum(ck, ck1)
        else:
            coh = np.minimum(_boxcar_coherence(ik_ovl, win=5), _boxcar_coherence(ik1_ovl, win=5))

        valid = (abs_esd > 1e-12) & np.isfinite(coh) & (coh >= float(coherence_threshold))
        if not np.any(valid):
            continue

        # Instantaneous frequency separation Delta f_ovl(tau) = f_inst_k - f_inst_{k+1}
        eta_ovl = (bk1.azimuth_time_s + l_k1 * dt)[:, None]
        f_k, _ = _compute_burst_inst_freq(primary, bi_k, eta_ovl, tau_s)
        f_k1, _ = _compute_burst_inst_freq(primary, bi_k1, eta_ovl, tau_s)
        df_ovl = f_k - f_k1

        # CRLB optimal phase weight: gamma^2 / (1 - gamma^2)
        g_v = np.clip(coh[valid], 0.01, 0.999)
        w_v = (g_v * g_v) / (1.0 - g_v * g_v)
        z_v = i_esd[valid] / abs_esd[valid]
        df_v = df_ovl[valid]

        all_z.append(z_v)
        all_df.append(df_v)
        all_w.append(w_v)

        # Per-overlap diagnostics
        ang_ovl = float(np.angle(np.sum(w_v * z_v)))
        mean_df_i = float(np.average(df_v, weights=w_v))
        dt_i = ang_ovl / (2.0 * math.pi * mean_df_i) if abs(mean_df_i) > 1.0 else 0.0
        per_overlap.append(
            {
                "burst_pair": [bi_k, bi_k1],
                "overlap_pixels": int(z_v.size),
                "pre_esd_phase_rad": round(ang_ovl, 6),
                "mean_delta_f_hz": round(mean_df_i, 2),
                "az_shift_lines": round(dt_i / dt, 6),
            }
        )

    if not all_z:
        return {
            "az_shift_lines": 0.0,
            "az_shift_s": 0.0,
            "az_shift_mm": 0.0,
            "pre_esd_phase_rad": 0.0,
            "mean_delta_f_hz": 0.0,
            "overlap_pixels": 0,
            "per_overlap": [],
        }

    z_cat = np.concatenate(all_z)
    df_cat = np.concatenate(all_df)
    w_cat = np.concatenate(all_w)
    w_cat = w_cat / np.maximum(np.sum(w_cat), 1e-12)

    pre_phase = float(np.angle(np.sum(w_cat * z_cat)))
    mean_df = float(np.sum(w_cat * df_cat))

    # Unambiguous TOPS ESD principal-branch refinement (prevents +-2*pi sidelobe jumps):
    #   Sampling secondary at sec_line + delta_t/dt shifts arg(I_ESD) by -2*pi*df_ovl*delta_t.
    #   Restrict the search to the unambiguous Nyquist half-period around the CRLB principal estimate.
    nyquist_dt_s = 0.49 / max(abs(mean_df), 1.0)
    search_dt_s = min(max_dt_s, nyquist_dt_s)
    dt0 = (
        float(np.clip(pre_phase / (2.0 * math.pi * mean_df), -search_dt_s, search_dt_s))
        if abs(mean_df) > 1.0
        else 0.0
    )
    lo = max(-search_dt_s, dt0 - 0.25 * nyquist_dt_s)
    hi = min(search_dt_s, dt0 + 0.25 * nyquist_dt_s)
    if hi <= lo:
        dt_best = dt0
    else:
        def _neg_obj(dt_s: float) -> float:
            return -float(np.sum(w_cat * np.real(z_cat * np.exp(-1j * 2.0 * math.pi * df_cat * dt_s))))

        opt = minimize_scalar(_neg_obj, bounds=(lo, hi), method="bounded", options={"xatol": 1e-10})
        dt_best = float(opt.x)
    shift_lines = dt_best / dt
    shift_mm = dt_best * v_ground_m_s * 1000.0

    return {
        "az_shift_lines": float(shift_lines),
        "az_shift_s": float(dt_best),
        "az_shift_mm": float(shift_mm),
        "pre_esd_phase_rad": float(pre_phase),
        "mean_delta_f_hz": float(mean_df),
        "overlap_pixels": int(z_cat.size),
        "per_overlap": per_overlap,
    }


def deburst_tops(
    burst_arrays: Sequence[np.ndarray],
    swath: S1TopsSwath,
    burst_indices: Sequence[int],
    *,
    col_range: Optional[Tuple[int, int]] = None,
) -> Tuple[np.ndarray, DeburstGrid]:
    """Stitch consecutive TOPS burst arrays at midpoint valid-line cuts."""
    if not burst_arrays or len(burst_arrays) != len(burst_indices):
        raise ValueError("burst_arrays and burst_indices must be non-empty and equal length.")

    dt = float(swath.azimuth_time_interval_s)
    c0 = int(col_range[0]) if col_range is not None else 0
    n_cols = int(np.asarray(burst_arrays[0]).shape[1])
    is_complex = any(np.iscomplexobj(a) for a in burst_arrays)
    dtype = np.complex128 if is_complex else np.float64

    order = sorted(range(len(burst_indices)), key=lambda idx: int(burst_indices[idx]))
    b_objs = [swath.bursts[int(burst_indices[idx])] for idx in order]
    arrs = [np.asarray(burst_arrays[idx], dtype=dtype) for idx in order]

    # Compute exact zero-Doppler valid start/end times per burst
    v_starts = [b.azimuth_time_s + b.first_valid_line * dt for b in b_objs]
    v_ends = [b.azimuth_time_s + b.last_valid_line * dt for b in b_objs]

    cut_times: List[float] = []
    for i in range(len(b_objs) - 1):
        ovl_start = max(v_starts[i], v_starts[i + 1])
        ovl_end = min(v_ends[i], v_ends[i + 1])
        if ovl_end >= ovl_start:
            cut_times.append(0.5 * (ovl_start + ovl_end))
        else:
            cut_times.append(0.5 * (v_ends[i] + v_starts[i + 1]))

    eta_start = v_starts[0]
    eta_end = v_ends[-1]
    n_lines = int(round((eta_end - eta_start) / dt)) + 1
    out = np.zeros((n_lines, n_cols), dtype=dtype)
    eta_out = eta_start + np.arange(n_lines, dtype=np.float64) * dt
    cut_rows: List[int] = []

    cc_grid = np.broadcast_to(np.arange(n_cols, dtype=np.float64)[None, :], (1, n_cols))
    for i, (b, arr) in enumerate(zip(b_objs, arrs)):
        lo_t = eta_start - 0.5 * dt if i == 0 else cut_times[i - 1]
        hi_t = eta_end + 0.5 * dt if i == len(b_objs) - 1 else cut_times[i]
        row_mask = (eta_out >= lo_t) & (eta_out < hi_t) if i < len(b_objs) - 1 else (eta_out >= lo_t)
        rows = np.flatnonzero(row_mask)
        if rows.size == 0:
            continue
        if i > 0:
            cut_rows.append(int(rows[0]))

        l_src = (eta_out[rows] - b.azimuth_time_s) / dt
        l_src_clip = np.clip(l_src, 0.0, float(arr.shape[0] - 1))
        frac = np.max(np.abs(l_src_clip - np.round(l_src_clip)))
        if frac < 1e-2:
            out[rows, :] = arr[np.round(l_src_clip).astype(np.int32), :]
        else:
            rr = np.broadcast_to(l_src_clip[:, None], (rows.size, n_cols))
            cc = np.broadcast_to(cc_grid, (rows.size, n_cols))
            if is_complex:
                re = map_coordinates(arr.real, [rr, cc], order=1, mode="nearest")
                im = map_coordinates(arr.imag, [rr, cc], order=1, mode="nearest")
                out[rows, :] = re + 1j * im
            else:
                out[rows, :] = map_coordinates(arr, [rr, cc], order=1, mode="nearest")

    grid = DeburstGrid(
        eta_start_s=float(eta_start),
        azimuth_time_interval_s=dt,
        slant_range_time_s=float(swath.slant_range_time_s),
        range_sampling_rate_hz=float(swath.range_sampling_rate_hz),
        sample_offset=c0,
        n_lines=n_lines,
        n_samples=n_cols,
        rg_looks=1,
        az_looks=1,
        burst_cut_rows=tuple(cut_rows),
    )
    return out, grid


def multilook_complex_interferogram(
    ifg_complex: np.ndarray,
    pri_power: np.ndarray,
    sec_power: np.ndarray,
    *,
    rg_looks: int = 10,
    az_looks: int = 2,
    coh_window: Tuple[int, int] = (5, 5),
) -> Tuple[np.ndarray, np.ndarray]:
    """Multilook a complex interferogram and compute normalized coherence in ``[0, 1]``."""
    al = max(1, int(az_looks))
    rl = max(1, int(rg_looks))
    h, w = ifg_complex.shape
    hm = (h // al) * al
    wm = (w // rl) * rl
    if hm == 0 or wm == 0:
        raise ValueError(f"Array shape {(h, w)} is smaller than look factors ({al}, {rl}).")

    def _ml_sum(arr: np.ndarray) -> np.ndarray:
        return arr[:hm, :wm].reshape(hm // al, al, wm // rl, rl).mean(axis=(1, 3))

    i_ml = _ml_sum(np.asarray(ifg_complex, dtype=np.complex128))
    p1_ml = _ml_sum(np.asarray(pri_power, dtype=np.float64))
    p2_ml = _ml_sum(np.asarray(sec_power, dtype=np.float64))

    wy, wx = max(1, int(coh_window[0])), max(1, int(coh_window[1]))
    num_re = uniform_filter(i_ml.real, size=(wy, wx), mode="nearest")
    num_im = uniform_filter(i_ml.imag, size=(wy, wx), mode="nearest")
    d1 = uniform_filter(np.maximum(p1_ml, 0.0), size=(wy, wx), mode="nearest")
    d2 = uniform_filter(np.maximum(p2_ml, 0.0), size=(wy, wx), mode="nearest")
    denom = np.sqrt(np.maximum(d1 * d2, 0.0))
    coh = np.where(denom > 1e-18, np.hypot(num_re, num_im) / np.maximum(denom, 1e-18), np.nan)
    coh = np.where(np.isfinite(coh), np.clip(coh, 0.0, 1.0), np.nan)
    # Mask pixels where either SLC had zero power (invalid burst edge)
    valid_ml = (p1_ml > 1e-18) & (p2_ml > 1e-18)
    i_ml = np.where(valid_ml, i_ml, 0.0 + 0.0j)
    coh = np.where(valid_ml, coh, np.nan)
    return i_ml, coh


def geocode_tops(
    radar_array: np.ndarray,
    swath: S1TopsSwath,
    grid: DeburstGrid,
    dem: Any,
    *,
    coherence: Optional[np.ndarray] = None,
    output_crs: str = "EPSG:4326",
    bounds: Optional[Tuple[float, float, float, float]] = None,
    geoid_offset_m: float = 0.0,
    is_phase: bool = True,
    device: str = "auto",
) -> RasterProduct:
    """Geocode a debursted/multilooked TOPS radar array onto a map-projected DEM grid."""
    from rasterio.transform import Affine
    from rasterio.warp import transform as warp_transform
    from rasterio.windows import from_bounds

    dem_prod = _coerce_dem(dem)
    if not isinstance(dem_prod, RasterProduct):
        raise ValueError("geocode_tops requires a RasterProduct or raster path DEM.")

    dem_arr = np.asarray(dem_prod.array, dtype=np.float64)
    dem_tf = Affine.from_gdal(*dem_prod.transform)
    dem_crs = str(dem_prod.crs or "EPSG:4326")
    dh, dw = dem_arr.shape

    if bounds is not None:
        win = from_bounds(*bounds, transform=dem_tf).round_offsets().round_lengths()
        c0 = max(0, min(dw, int(win.col_off)))
        r0 = max(0, min(dh, int(win.row_off)))
        cw = max(0, min(dw - c0, int(win.width)))
        rh = max(0, min(dh - r0, int(win.height)))
        if cw <= 0 or rh <= 0:
            raise ValueError(f"Requested geocode bounds {bounds} do not intersect DEM.")
        dem_sub = dem_arr[r0 : r0 + rh, c0 : c0 + cw]
        out_aff = Affine(
            dem_tf.a,
            dem_tf.b,
            dem_tf.a * c0 + dem_tf.b * r0 + dem_tf.c,
            dem_tf.d,
            dem_tf.e,
            dem_tf.d * c0 + dem_tf.e * r0 + dem_tf.f,
        )
    else:
        dem_sub = dem_arr
        out_aff = dem_tf

    oh, ow = dem_sub.shape
    cc, rr = np.meshgrid(np.arange(ow, dtype=np.float64) + 0.5, np.arange(oh, dtype=np.float64) + 0.5)
    x_map = out_aff.a * cc + out_aff.b * rr + out_aff.c
    y_map = out_aff.d * cc + out_aff.e * rr + out_aff.f

    if dem_crs.upper() in ("EPSG:4326", "OGC:CRS84", "WGS84"):
        lon_2d, lat_2d = x_map, y_map
    else:
        lons, lats = warp_transform(dem_crs, "EPSG:4326", x_map.ravel().tolist(), y_map.ravel().tolist())
        lon_2d = np.asarray(lons, dtype=np.float64).reshape(oh, ow)
        lat_2d = np.asarray(lats, dtype=np.float64).reshape(oh, ow)

    h_ell = np.where(np.isfinite(dem_sub), dem_sub, 0.0) + float(geoid_offset_m)
    rad = geo_to_radar(swath, lon_2d, lat_2d, h_ell, device=device)

    eta = rad["azimuth_time_s"]
    sample = rad["sample"]
    r_idx = ((eta - grid.eta_start_s) / grid.azimuth_time_interval_s - 0.5 * (grid.az_looks - 1)) / float(grid.az_looks)
    c_idx = ((sample - float(grid.sample_offset)) - 0.5 * (grid.rg_looks - 1)) / float(grid.rg_looks)

    arr = np.asarray(radar_array)
    mh, mw = arr.shape
    in_bounds = (
        np.isfinite(r_idx)
        & np.isfinite(c_idx)
        & (r_idx >= 0.0)
        & (r_idx <= float(mh - 1))
        & (c_idx >= 0.0)
        & (c_idx <= float(mw - 1))
    )
    sr = np.where(in_bounds, r_idx, -10.0)
    sc = np.where(in_bounds, c_idx, -10.0)

    if np.iscomplexobj(arr):
        re_g = map_coordinates(arr.real, [sr, sc], order=1, mode="constant", cval=0.0)
        im_g = map_coordinates(arr.imag, [sr, sc], order=1, mode="constant", cval=0.0)
        mag_g = np.hypot(re_g, im_g)
        valid_g = in_bounds & (mag_g > 1e-18)
        if is_phase:
            out_arr = np.where(valid_g, np.arctan2(im_g, re_g), np.nan)
            units = "rad"
        else:
            out_arr = np.where(valid_g, re_g + 1j * im_g, np.nan + 1j * np.nan)
            units = "complex"
    else:
        arr_f = np.asarray(arr, dtype=np.float64)
        mask_f = np.isfinite(arr_f)
        if is_phase:
            re_g = map_coordinates(np.where(mask_f, np.cos(arr_f), 0.0), [sr, sc], order=1, mode="constant", cval=0.0)
            im_g = map_coordinates(np.where(mask_f, np.sin(arr_f), 0.0), [sr, sc], order=1, mode="constant", cval=0.0)
            wt_g = map_coordinates(mask_f.astype(np.float64), [sr, sc], order=1, mode="constant", cval=0.0)
            valid_g = in_bounds & (wt_g > 0.5) & (np.hypot(re_g, im_g) > 1e-12)
            out_arr = np.where(valid_g, np.arctan2(im_g, re_g), np.nan)
            units = "rad"
        else:
            out_arr = map_coordinates(np.where(mask_f, arr_f, 0.0), [sr, sc], order=1, mode="constant", cval=np.nan)
            wt_g = map_coordinates(mask_f.astype(np.float64), [sr, sc], order=1, mode="constant", cval=0.0)
            valid_g = in_bounds & (wt_g > 0.5)
            out_arr = np.where(valid_g, out_arr / np.maximum(wt_g, 1e-12), np.nan)
            units = "raw"

    coh_geo: Optional[np.ndarray] = None
    if coherence is not None:
        cf = np.asarray(coherence, dtype=np.float64)
        cm = np.isfinite(cf)
        cw_g = map_coordinates(cm.astype(np.float64), [sr, sc], order=1, mode="constant", cval=0.0)
        c_val = map_coordinates(np.where(cm, cf, 0.0), [sr, sc], order=1, mode="constant", cval=0.0)
        coh_geo = np.where(valid_g & (cw_g > 0.5), np.clip(c_val / np.maximum(cw_g, 1e-12), 0.0, 1.0), np.nan)

    out_tf = tuple(float(v) for v in out_aff.to_gdal())
    out_prod = RasterProduct(
        array=out_arr,
        transform=(out_tf[0], out_tf[1], out_tf[2], out_tf[3], out_tf[4], out_tf[5]),
        crs=dem_crs,
        units=units,
        coherence=coh_geo,
        s1_metadata={
            "mission": swath.mission,
            "pass": swath.pass_direction,
            "subswath": swath.subswath,
            "polarization": swath.polarization,
            "radarFrequencyHz": swath.radar_frequency_hz,
            "wavelength_m": swath.wavelength_m,
        },
        metadata={
            "engine": "sarlab-native-tops",
            "mode": "wrapped_phase_tops",
            "rg_looks": grid.rg_looks,
            "az_looks": grid.az_looks,
            "geoid_offset_m": float(geoid_offset_m),
            "stats": array_stats(out_arr),
        },
    )

    if output_crs and output_crs.upper() != dem_crs.upper():
        from rasterio.warp import Resampling, calculate_default_transform, reproject

        dst_tf, dst_w, dst_h = calculate_default_transform(
            dem_crs, output_crs, ow, oh, *out_prod.bounds
        )
        dst_arr = np.full((dst_h, dst_w), np.nan, dtype=np.float64)
        reproject(
            source=out_arr,
            destination=dst_arr,
            src_transform=out_aff,
            src_crs=dem_crs,
            dst_transform=dst_tf,
            dst_crs=output_crs,
            src_nodata=np.nan,
            dst_nodata=np.nan,
            resampling=Resampling.nearest if is_phase else Resampling.bilinear,
        )
        dst_coh = None
        if coh_geo is not None:
            dst_coh = np.full((dst_h, dst_w), np.nan, dtype=np.float64)
            reproject(
                source=coh_geo,
                destination=dst_coh,
                src_transform=out_aff,
                src_crs=dem_crs,
                dst_transform=dst_tf,
                dst_crs=output_crs,
                src_nodata=np.nan,
                dst_nodata=np.nan,
                resampling=Resampling.bilinear,
            )
        dtf = tuple(float(v) for v in dst_tf.to_gdal())
        out_prod = out_prod.with_array(
            dst_arr,
            transform=(dtf[0], dtf[1], dtf[2], dtf[3], dtf[4], dtf[5]),
            crs=output_crs,
            coherence=dst_coh,
            keep_coherence=False,
            stats=array_stats(dst_arr),
        )
    return out_prod


def discover_s1_subswaths(
    safe_or_zip: Union[str, Path, Tuple[Union[bytes, str, Path], str]],
    polarization: str = "VV",
) -> List[str]:
    """List available IW subswaths (e.g. ``['IW1', 'IW2', 'IW3']``) inside a Sentinel-1 product."""
    pol = polarization.lower()
    if isinstance(safe_or_zip, tuple) and len(safe_or_zip) == 2:
        sw = parse_s1_tops_xml(safe_or_zip[0])
        return [sw.subswath.upper()]

    path = Path(safe_or_zip).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"Sentinel-1 product not found: {path}")

    names: List[str] = []
    if path.is_dir():
        ann_dir = path / "annotation"
        if ann_dir.is_dir():
            names = [p.name for p in sorted(ann_dir.glob("*.xml"))]
    elif zipfile.is_zipfile(path):
        with zipfile.ZipFile(path, "r") as zf:
            names = [
                n for n in zf.namelist()
                if "/annotation/" in n.lower()
                and "/calibration/" not in n.lower()
                and "/rfi/" not in n.lower()
                and "noise" not in n.lower()
                and n.lower().endswith(".xml")
            ]

    found: List[str] = []
    for candidate in ("iw1", "iw2", "iw3"):
        if any(candidate in n.lower() and pol in n.lower() for n in names):
            found.append(candidate.upper())
    if not found:
        for candidate in ("iw1", "iw2", "iw3"):
            if any(candidate in n.lower() for n in names):
                found.append(candidate.upper())
    return found


def _resolve_subswath_list(
    safe_or_zip: Union[str, Path, Tuple[Union[bytes, str, Path], str]],
    subswath: Union[str, Sequence[str]],
    polarization: str,
) -> List[str]:
    if isinstance(subswath, (list, tuple)):
        items = [str(s).strip().upper() for s in subswath if str(s).strip()]
        return items or discover_s1_subswaths(safe_or_zip, polarization=polarization)
    raw = str(subswath or "IW1").strip().upper()
    if raw in ("ALL", "AUTO", "IW"):
        return discover_s1_subswaths(safe_or_zip, polarization=polarization)
    if "," in raw or ";" in raw:
        return [tok.strip() for tok in raw.replace(";", ",").split(",") if tok.strip()]
    return [raw]


def merge_tops_subswaths(
    products: Sequence[RasterProduct],
    *,
    align_phase_offset: bool = True,
    feather_px: int = 12,
) -> RasterProduct:
    """Seamlessly merge geocoded TOPS subswath interferograms (IW1+IW2+IW3).

    Aligns inter-swath constant circular phase offsets over overlap zones using
    coherence-weighted phasor averaging and blends seams via EDT feather weights
    in complex ``(cos phi, sin phi)`` space.
    """
    if not products:
        raise ValueError("merge_tops_subswaths requires at least one RasterProduct.")
    if len(products) == 1:
        return products[0]

    from rasterio.transform import Affine
    from rasterio.warp import Resampling, reproject

    ref = products[0]
    ref_crs = str(ref.crs or "EPSG:4326")
    same_grid = all(
        p.shape == ref.shape and tuple(p.transform) == tuple(ref.transform) and str(p.crs or "EPSG:4326") == ref_crs
        for p in products[1:]
    )

    if same_grid:
        out_shape = ref.shape
        out_tf = tuple(float(v) for v in ref.transform)
        reproj_items: List[Tuple[np.ndarray, np.ndarray]] = []
        for p in products:
            arr = np.asarray(p.array, dtype=np.float64)
            coh = (
                np.asarray(p.coherence, dtype=np.float64)
                if p.coherence is not None and p.coherence.shape == out_shape
                else np.where(np.isfinite(arr), 1.0, np.nan)
            )
            reproj_items.append((arr, coh))
    else:
        aff0 = Affine.from_gdal(*ref.transform)
        dx = abs(float(aff0.a))
        dy = abs(float(aff0.e))
        b_list = [p.bounds for p in products]
        west = min(b[0] for b in b_list)
        south = min(b[1] for b in b_list)
        east = max(b[2] for b in b_list)
        north = max(b[3] for b in b_list)
        ow = max(1, int(round((east - west) / dx)))
        oh = max(1, int(round((north - south) / dy)))
        out_shape = (oh, ow)
        out_aff = Affine(dx, 0.0, west, 0.0, -dy, north)
        out_tf = tuple(float(v) for v in out_aff.to_gdal())

        reproj_items = []
        for p in products:
            src_arr = np.asarray(p.array, dtype=np.float64)
            src_aff = Affine.from_gdal(*p.transform)
            src_crs = str(p.crs or ref_crs)
            src_re = np.where(np.isfinite(src_arr), np.cos(src_arr), np.nan)
            src_im = np.where(np.isfinite(src_arr), np.sin(src_arr), np.nan)
            dst_re = np.full(out_shape, np.nan, dtype=np.float64)
            dst_im = np.full(out_shape, np.nan, dtype=np.float64)
            reproject(src_re, dst_re, src_transform=src_aff, src_crs=src_crs, dst_transform=out_aff, dst_crs=ref_crs, src_nodata=np.nan, dst_nodata=np.nan, resampling=Resampling.bilinear)
            reproject(src_im, dst_im, src_transform=src_aff, src_crs=src_crs, dst_transform=out_aff, dst_crs=ref_crs, src_nodata=np.nan, dst_nodata=np.nan, resampling=Resampling.bilinear)
            mag = np.hypot(dst_re, dst_im)
            dst_phi = np.where(np.isfinite(mag) & (mag > 1e-6), np.arctan2(dst_im, dst_re), np.nan)

            src_coh = (
                np.asarray(p.coherence, dtype=np.float64)
                if p.coherence is not None and p.coherence.shape == p.shape
                else np.where(np.isfinite(src_arr), 1.0, np.nan)
            )
            dst_coh = np.full(out_shape, np.nan, dtype=np.float64)
            reproject(src_coh, dst_coh, src_transform=src_aff, src_crs=src_crs, dst_transform=out_aff, dst_crs=ref_crs, src_nodata=np.nan, dst_nodata=np.nan, resampling=Resampling.bilinear)
            reproj_items.append((dst_phi, np.where(np.isfinite(dst_phi), np.clip(dst_coh, 0.0, 1.0), np.nan)))

    f_px = max(1.0, float(feather_px))
    acc_re = np.zeros(out_shape, dtype=np.float64)
    acc_im = np.zeros(out_shape, dtype=np.float64)
    acc_coh = np.zeros(out_shape, dtype=np.float64)
    acc_wt = np.zeros(out_shape, dtype=np.float64)
    offsets_rad: List[float] = [0.0]
    merged_names: List[str] = []

    for idx, (p, (phi, coh)) in enumerate(zip(products, reproj_items)):
        sw_name = str(p.s1_metadata.get("subswath") or f"SW{idx + 1}")
        merged_names.append(sw_name)
        valid = np.isfinite(phi)
        if not np.any(valid):
            if idx > 0:
                offsets_rad.append(0.0)
            continue

        if idx > 0 and align_phase_offset:
            ovl = valid & (acc_wt > 0.0)
            if np.any(ovl):
                acc_phi = np.arctan2(acc_im[ovl], acc_re[ovl])
                w_ovl = np.where(np.isfinite(coh[ovl]), np.clip(coh[ovl], 0.05, 1.0), 0.5)
                d_phi = float(np.angle(np.sum(w_ovl * np.exp(1j * (acc_phi - phi[ovl])))))
                phi = np.where(valid, phi + d_phi, np.nan)
                offsets_rad.append(round(d_phi, 6))
            else:
                offsets_rad.append(0.0)
        elif idx > 0:
            offsets_rad.append(0.0)

        dist = distance_transform_edt(valid)
        w_feather = np.clip(dist / f_px, 0.05, 1.0)
        w_coh = np.where(np.isfinite(coh), np.clip(coh, 0.05, 1.0), 0.5)
        wt = np.where(valid, w_feather * w_coh, 0.0)

        acc_re += wt * np.where(valid, np.cos(phi), 0.0)
        acc_im += wt * np.where(valid, np.sin(phi), 0.0)
        acc_coh += wt * np.where(np.isfinite(coh) & valid, coh, 0.0)
        acc_wt += wt

    has_data = acc_wt > 0.0
    out_phi = np.where(has_data, np.arctan2(acc_im, acc_re), np.nan)
    out_coh = np.where(has_data, np.clip(acc_coh / np.maximum(acc_wt, 1e-12), 0.0, 1.0), np.nan)
    return RasterProduct(
        array=out_phi,
        transform=(out_tf[0], out_tf[1], out_tf[2], out_tf[3], out_tf[4], out_tf[5]),
        crs=ref_crs,
        units="rad",
        coherence=out_coh,
        s1_metadata={**ref.s1_metadata, "subswath": "+".join(merged_names)},
        metadata={
            **ref.metadata,
            "engine": "sarlab-native-tops",
            "mode": "wrapped_phase_tops_merged",
            "subswaths_merged": merged_names,
            "subswath_phase_offsets_rad": offsets_rad,
            "stats": array_stats(out_phi),
        },
    )


def _apply_auto_orbit(
    swath: S1TopsSwath,
    explicit_eof: Optional[Union[str, Path, bytes]],
    auto_orbit: bool,
    orbit_cache_dir: Optional[Union[str, Path]],
    orbit_memo: Optional[Dict[Tuple[str, str], Path]] = None,
) -> Tuple[S1TopsSwath, Optional[str]]:
    if explicit_eof is not None:
        return swath, str(explicit_eof)
    if not auto_orbit or not swath.bursts:
        return swath, None
    t_utc = swath.bursts[0].azimuth_time_utc
    key = (swath.mission, t_utc[:13])
    if orbit_memo is not None and key in orbit_memo:
        eof_p = orbit_memo[key]
    else:
        eof_p = fetch_s1_orbit(swath.mission, t_utc, cache_dir=orbit_cache_dir)
        if orbit_memo is not None:
            orbit_memo[key] = eof_p
    return swath.with_orbit(parse_poeorb_eof(eof_p)), str(eof_p)


def _run_single_subswath_interferogram(
    primary_safe: Union[str, Path, Tuple[Union[bytes, str, Path], str]],
    secondary_safe: Union[str, Path, Tuple[Union[bytes, str, Path], str]],
    dem_prod: Any,
    *,
    sw_name: str,
    polarization: str,
    primary_orbit_eof: Optional[Union[str, Path, bytes]],
    secondary_orbit_eof: Optional[Union[str, Path, bytes]],
    auto_orbit: bool,
    orbit_cache_dir: Optional[Union[str, Path]],
    orbit_memo: Dict[Tuple[str, str], Path],
    burst_indices: Optional[Sequence[int]],
    bounds: Optional[Tuple[float, float, float, float]],
    apply_esd: bool,
    remove_topo_phase: bool,
    rg_looks: int,
    az_looks: int,
    coh_window: Tuple[int, int],
    geocode: bool,
    output_crs: str,
    geoid_offset_m: float,
    device: str,
) -> Optional[RasterProduct]:
    pri_swath, pri_meas = open_s1_tops_safe(primary_safe, subswath=sw_name, polarization=polarization, orbit_eof=primary_orbit_eof)
    sec_swath, sec_meas = open_s1_tops_safe(secondary_safe, subswath=sw_name, polarization=polarization, orbit_eof=secondary_orbit_eof)

    pri_swath, pri_eof_used = _apply_auto_orbit(pri_swath, primary_orbit_eof, auto_orbit, orbit_cache_dir, orbit_memo)
    sec_swath, sec_eof_used = _apply_auto_orbit(sec_swath, secondary_orbit_eof, auto_orbit, orbit_cache_dir, orbit_memo)

    matched = match_tops_bursts(pri_swath, sec_swath, bounds=bounds)
    if burst_indices is not None:
        want = {int(i) for i in burst_indices}
        matched = [(pi, si) for pi, si in matched if pi in want]
    if not matched:
        return None

    pri_slcs: List[np.ndarray] = []
    sec_resamps: List[np.ndarray] = []
    topo_phases: List[np.ndarray] = []
    geo_caches: List[Dict[str, np.ndarray]] = []
    sec_raws: List[np.ndarray] = []
    pri_indices: List[int] = []
    sec_indices: List[int] = []

    for pi, si in matched:
        z_pri = read_s1_burst(pri_meas, pri_swath, pi)
        z_sec = read_s1_burst(sec_meas, sec_swath, si)
        res = resample_tops_burst(
            z_sec,
            pri_swath,
            sec_swath,
            pi,
            si,
            dem_prod,
            esd_shift_lines=0.0,
            geoid_offset_m=geoid_offset_m,
            device=device,
        )
        pri_slcs.append(z_pri)
        sec_raws.append(z_sec)
        sec_resamps.append(res["secondary_resampled"])
        topo_phases.append(res["topo_phase_rad"])
        geo_caches.append(res["primary_geo_cache"])
        pri_indices.append(pi)
        sec_indices.append(si)

    def _form_burst_ifgs(sec_list: List[np.ndarray]) -> List[np.ndarray]:
        out_ifgs: List[np.ndarray] = []
        for zp, zs, tphi in zip(pri_slcs, sec_list, topo_phases):
            ifg_b = zp * np.conj(zs)
            if remove_topo_phase:
                ifg_b = ifg_b * np.exp(1j * np.nan_to_num(tphi, nan=0.0))
            out_ifgs.append(ifg_b)
        return out_ifgs

    burst_ifgs = _form_burst_ifgs(sec_resamps)
    esd_info: Dict[str, Any] = {"az_shift_lines": 0.0, "applied": False}

    if apply_esd and len(pri_indices) >= 2:
        esd = estimate_esd_shift(burst_ifgs, pri_swath, pri_indices)
        esd_info = {**esd, "applied": bool(esd["overlap_pixels"] > 0 and abs(esd["az_shift_lines"]) > 1e-6)}
        if esd_info["applied"]:
            sec_resamps_2: List[np.ndarray] = []
            for pi, si, z_sec, gcache in zip(pri_indices, sec_indices, sec_raws, geo_caches):
                res2 = resample_tops_burst(
                    z_sec,
                    pri_swath,
                    sec_swath,
                    pi,
                    si,
                    dem_prod,
                    esd_shift_lines=esd["az_shift_lines"],
                    geoid_offset_m=geoid_offset_m,
                    primary_geo_cache=gcache,
                    device=device,
                )
                sec_resamps_2.append(res2["secondary_resampled"])
            sec_resamps = sec_resamps_2
            burst_ifgs = _form_burst_ifgs(sec_resamps)

    ifg_deb, grid = deburst_tops(burst_ifgs, pri_swath, pri_indices)
    p1_deb, _ = deburst_tops([np.abs(z) ** 2 for z in pri_slcs], pri_swath, pri_indices)
    p2_deb, _ = deburst_tops([np.abs(z) ** 2 for z in sec_resamps], pri_swath, pri_indices)

    ifg_ml, coh_ml = multilook_complex_interferogram(
        ifg_deb, p1_deb, p2_deb, rg_looks=rg_looks, az_looks=az_looks, coh_window=coh_window
    )
    ml_grid = DeburstGrid(
        eta_start_s=grid.eta_start_s,
        azimuth_time_interval_s=grid.azimuth_time_interval_s,
        slant_range_time_s=grid.slant_range_time_s,
        range_sampling_rate_hz=grid.range_sampling_rate_hz,
        sample_offset=grid.sample_offset,
        n_lines=ifg_ml.shape[0],
        n_samples=ifg_ml.shape[1],
        rg_looks=max(1, int(rg_looks)),
        az_looks=max(1, int(az_looks)),
        burst_cut_rows=grid.burst_cut_rows,
    )

    if geocode:
        prod = geocode_tops(
            ifg_ml,
            pri_swath,
            ml_grid,
            dem_prod,
            coherence=coh_ml,
            output_crs=output_crs,
            bounds=bounds,
            geoid_offset_m=geoid_offset_m,
            is_phase=True,
            device=device,
        )
        prod.metadata["esd"] = esd_info
        prod.metadata["bursts_processed"] = pri_indices
        prod.metadata["topo_phase_removed"] = bool(remove_topo_phase)
        if pri_eof_used:
            prod.metadata["primary_orbit_eof"] = pri_eof_used
        if sec_eof_used:
            prod.metadata["secondary_orbit_eof"] = sec_eof_used
        return prod

    wrapped = np.where(np.abs(ifg_ml) > 1e-18, np.angle(ifg_ml), np.nan)
    return RasterProduct(
        array=wrapped,
        transform=(0.0, float(rg_looks), 0.0, 0.0, 0.0, -float(az_looks)),
        crs="RADAR",
        units="rad",
        coherence=coh_ml,
        s1_metadata={
            "mission": pri_swath.mission,
            "pass": pri_swath.pass_direction,
            "subswath": pri_swath.subswath,
            "polarization": pri_swath.polarization,
            "wavelength_m": pri_swath.wavelength_m,
        },
        metadata={
            "engine": "sarlab-native-tops",
            "mode": "wrapped_phase_tops_radar",
            "esd": esd_info,
            "bursts_processed": pri_indices,
            "topo_phase_removed": bool(remove_topo_phase),
            "rg_looks": ml_grid.rg_looks,
            "az_looks": ml_grid.az_looks,
            "stats": array_stats(wrapped),
        },
    )


def tops_interferogram(
    primary_safe: Union[str, Path, Tuple[Union[bytes, str, Path], str]],
    secondary_safe: Union[str, Path, Tuple[Union[bytes, str, Path], str]],
    dem: Any,
    *,
    subswath: Union[str, Sequence[str]] = "IW1",
    polarization: str = "VV",
    primary_orbit_eof: Optional[Union[str, Path, bytes]] = None,
    secondary_orbit_eof: Optional[Union[str, Path, bytes]] = None,
    auto_orbit: bool = False,
    orbit_cache_dir: Optional[Union[str, Path]] = None,
    burst_indices: Optional[Sequence[int]] = None,
    bounds: Optional[Tuple[float, float, float, float]] = None,
    apply_esd: bool = True,
    remove_topo_phase: bool = True,
    rg_looks: int = 10,
    az_looks: int = 2,
    coh_window: Tuple[int, int] = (5, 5),
    geocode: bool = True,
    output_crs: str = "EPSG:4326",
    geoid_offset_m: float = 0.0,
    device: str = "auto",
) -> RasterProduct:
    """End-to-end native Level-1 Sentinel-1 IW TOPS SLC -> Geocoded Interferogram.

    Supports single subswath (``"IW1"``), multi-subswath merge (``"IW1,IW2"`` or
    ``["IW1", "IW2"]``), or automatic subswath discovery (``"AUTO"`` / ``"ALL"``).
    Set ``auto_orbit=True`` to automatically fetch & cache ESA ``AUX_POEORB`` orbits.
    """
    dem_prod = _coerce_dem(dem)
    sw_list = _resolve_subswath_list(primary_safe, subswath, polarization)
    if len(sw_list) > 1 and not geocode:
        raise ValueError("Multi-subswath merge requires geocode=True.")

    orbit_memo: Dict[Tuple[str, str], Path] = {}
    results: List[RasterProduct] = []
    for sw_name in sw_list:
        res = _run_single_subswath_interferogram(
            primary_safe,
            secondary_safe,
            dem_prod,
            sw_name=sw_name,
            polarization=polarization,
            primary_orbit_eof=primary_orbit_eof,
            secondary_orbit_eof=secondary_orbit_eof,
            auto_orbit=auto_orbit,
            orbit_cache_dir=orbit_cache_dir,
            orbit_memo=orbit_memo,
            burst_indices=burst_indices,
            bounds=bounds,
            apply_esd=apply_esd,
            remove_topo_phase=remove_topo_phase,
            rg_looks=rg_looks,
            az_looks=az_looks,
            coh_window=coh_window,
            geocode=geocode,
            output_crs=output_crs,
            geoid_offset_m=geoid_offset_m,
            device=device,
        )
        if res is not None:
            results.append(res)

    if not results:
        raise ValueError("No overlapping Sentinel-1 TOPS bursts matched the requested inputs/bounds.")
    if len(results) == 1:
        return results[0]
    return merge_tops_subswaths(results, align_phase_offset=True)


def tops_stack(
    safe_scenes: Sequence[Union[str, Path, Tuple[Union[bytes, str, Path], str]]],
    dem: Any,
    *,
    dates: Optional[Sequence[str]] = None,
    orbit_eofs: Optional[Sequence[Optional[Union[str, Path, bytes]]]] = None,
    auto_orbit: bool = False,
    orbit_cache_dir: Optional[Union[str, Path]] = None,
    subswath: Union[str, Sequence[str]] = "IW1",
    polarization: str = "VV",
    reference_index: int = 0,
    burst_indices: Optional[Sequence[int]] = None,
    bounds: Optional[Tuple[float, float, float, float]] = None,
    max_neighbors: int = 2,
    max_temporal_baseline_days: Optional[float] = None,
    date_pairs: Optional[Sequence[Tuple[int, int]]] = None,
    apply_esd: bool = True,
    remove_topo_phase: bool = True,
    rg_looks: int = 10,
    az_looks: int = 2,
    coh_window: Tuple[int, int] = (5, 5),
    filter_alpha: float = 0.75,
    unwrap_mode: str = "auto",
    unwrap_cost: str = "smooth",
    apply_aps_filter: bool = True,
    spatial_sigma_px: float = 6.0,
    temporal_sigma_days: float = 40.0,
    reference_point: Optional[Tuple[int, int]] = None,
    reference_lonlat: Optional[Tuple[float, float]] = None,
    output_crs: str = "EPSG:4326",
    geoid_offset_m: float = 0.0,
    device: str = "auto",
) -> TimeSeriesProduct:
    """Single-master multi-date raw Level-1 Sentinel-1 TOPS SLC -> TimeSeriesProduct.

    Supports single subswath (``"IW1"``), multi-subswath merge (``"IW1,IW2"`` /
    ``"AUTO"``), automatic ESA ``AUX_POEORB`` download (``auto_orbit=True``), and
    optional CUDA GPU acceleration (``device="auto"``).
    """
    from datetime import date as _date

    from . import insar

    n_scenes = len(safe_scenes)
    if n_scenes < 2:
        raise ValueError(f"tops_stack requires at least 2 Sentinel-1 scenes (got {n_scenes}).")
    if dates is not None and len(dates) != n_scenes:
        raise ValueError("dates length must match safe_scenes length.")
    if orbit_eofs is not None and len(orbit_eofs) != n_scenes:
        raise ValueError("orbit_eofs length must match safe_scenes length.")
    if not (0 <= int(reference_index) < n_scenes):
        raise ValueError(f"reference_index {reference_index} out of range [0, {n_scenes - 1}].")

    dem_prod = _coerce_dem(dem)
    sw_list = _resolve_subswath_list(safe_scenes[int(reference_index)], subswath, polarization)
    orbit_memo: Dict[Tuple[str, str], Path] = {}

    # Prepare per-subswath coregistered stacks (each reusing geometry caches across all N-1 dates)
    prepared_swaths: List[Dict[str, Any]] = []
    dates_sorted: List[str] = []
    ref_date_str = ""
    esd_by_swath: Dict[str, Dict[str, Dict[str, Any]]] = {}

    for sw_name in sw_list:
        entries: List[Dict[str, Any]] = []
        for idx, scene in enumerate(safe_scenes):
            eof = orbit_eofs[idx] if orbit_eofs is not None else None
            sw, meas = open_s1_tops_safe(scene, subswath=sw_name, polarization=polarization, orbit_eof=eof)
            if not sw.bursts:
                raise ValueError(f"Scene #{idx} subswath {sw_name} contains no TOPS bursts.")
            sw, _eof_used = _apply_auto_orbit(sw, eof, auto_orbit, orbit_cache_dir, orbit_memo)
            acq_s = float(sw.bursts[0].azimuth_time_s)
            acq_date = str(dates[idx]) if dates is not None else str(sw.bursts[0].azimuth_time_utc)[:10]
            entries.append(
                {
                    "orig_idx": idx,
                    "is_ref": idx == int(reference_index),
                    "swath": sw,
                    "meas": meas,
                    "acq_s": acq_s,
                    "date": acq_date,
                }
            )
        entries.sort(key=lambda item: item["acq_s"])
        ref_pos = next(i for i, e in enumerate(entries) if e["is_ref"])
        ref_entry = entries[ref_pos]
        ref_swath: S1TopsSwath = ref_entry["swath"]
        if not dates_sorted:
            dates_sorted = [str(e["date"]) for e in entries]
            ref_date_str = dates_sorted[ref_pos]

        common_pri: Optional[set[int]] = None
        pair_maps: List[Dict[int, int]] = []
        for i, entry in enumerate(entries):
            if i == ref_pos:
                pmap = {b.index: b.index for b in ref_swath.bursts}
                if bounds is not None:
                    m_ref = match_tops_bursts(ref_swath, ref_swath, bounds=bounds)
                    pmap = {pi: si for pi, si in m_ref}
            else:
                m = match_tops_bursts(ref_swath, entry["swath"], bounds=bounds)
                pmap = {pi: si for pi, si in m}
            pair_maps.append(pmap)
            keys = set(pmap.keys())
            common_pri = keys if common_pri is None else (common_pri & keys)

        if burst_indices is not None:
            want = {int(b) for b in burst_indices}
            common_pri = (common_pri or set()) & want

        ref_bursts = sorted(common_pri or set())
        if not ref_bursts:
            continue

        ref_slcs: List[np.ndarray] = [read_s1_burst(ref_entry["meas"], ref_swath, bi) for bi in ref_bursts]
        geo_caches: List[Optional[Dict[str, np.ndarray]]] = [None] * len(ref_bursts)
        flat_bursts_by_epoch: List[List[np.ndarray]] = []
        esd_per_epoch: Dict[str, Dict[str, Any]] = {}

        for i, entry in enumerate(entries):
            if i == ref_pos:
                flat_bursts_by_epoch.append(ref_slcs)
                esd_per_epoch[entry["date"]] = {"az_shift_lines": 0.0, "applied": False, "is_reference": True}
                continue

            sec_swath: S1TopsSwath = entry["swath"]
            pmap = pair_maps[i]
            sec_raws: List[np.ndarray] = []
            sec_resamps: List[np.ndarray] = []
            topo_phases: List[np.ndarray] = []
            for k, bi_ref in enumerate(ref_bursts):
                bi_sec = pmap[bi_ref]
                z_sec = read_s1_burst(entry["meas"], sec_swath, bi_sec)
                sec_raws.append(z_sec)
                res = resample_tops_burst(
                    z_sec,
                    ref_swath,
                    sec_swath,
                    bi_ref,
                    bi_sec,
                    dem_prod,
                    esd_shift_lines=0.0,
                    geoid_offset_m=geoid_offset_m,
                    primary_geo_cache=geo_caches[k],
                    device=device,
                )
                if geo_caches[k] is None:
                    geo_caches[k] = res["primary_geo_cache"]
                sec_resamps.append(res["secondary_resampled"])
                topo_phases.append(res["topo_phase_rad"])

            esd_info: Dict[str, Any] = {"az_shift_lines": 0.0, "applied": False}
            if apply_esd and len(ref_bursts) >= 2:
                ifgs_ref = [
                    zr * np.conj(zs) * np.exp(1j * np.nan_to_num(tp, nan=0.0))
                    for zr, zs, tp in zip(ref_slcs, sec_resamps, topo_phases)
                ]
                esd = estimate_esd_shift(ifgs_ref, ref_swath, ref_bursts)
                esd_info = {**esd, "applied": bool(esd["overlap_pixels"] > 0 and abs(esd["az_shift_lines"]) > 1e-6)}
                if esd_info["applied"]:
                    sec_resamps_2: List[np.ndarray] = []
                    for k, bi_ref in enumerate(ref_bursts):
                        bi_sec = pmap[bi_ref]
                        res2 = resample_tops_burst(
                            sec_raws[k],
                            ref_swath,
                            sec_swath,
                            bi_ref,
                            bi_sec,
                            dem_prod,
                            esd_shift_lines=esd["az_shift_lines"],
                            geoid_offset_m=geoid_offset_m,
                            primary_geo_cache=geo_caches[k],
                            device=device,
                        )
                        sec_resamps_2.append(res2["secondary_resampled"])
                    sec_resamps = sec_resamps_2

            esd_per_epoch[entry["date"]] = esd_info
            z_flat = (
                [zs * np.exp(-1j * np.nan_to_num(tp, nan=0.0)) for zs, tp in zip(sec_resamps, topo_phases)]
                if remove_topo_phase
                else sec_resamps
            )
            flat_bursts_by_epoch.append(z_flat)

        esd_by_swath[sw_name] = esd_per_epoch
        prepared_swaths.append(
            {
                "sw_name": sw_name,
                "ref_swath": ref_swath,
                "ref_bursts": ref_bursts,
                "flat_bursts_by_epoch": flat_bursts_by_epoch,
            }
        )

    if not prepared_swaths:
        raise ValueError("No common overlapping TOPS bursts found across all stack scenes.")

    # Build SBAS pair network
    if date_pairs is not None:
        pairs = [(int(a), int(b)) for a, b in date_pairs]
    else:
        parsed_dates: List[Optional[_date]] = []
        for ds in dates_sorted:
            try:
                parsed_dates.append(_date.fromisoformat(ds[:10]))
            except ValueError:
                parsed_dates.append(None)

        mn = max(1, int(max_neighbors))
        pairs = []
        for i in range(n_scenes):
            for step in range(1, mn + 1):
                j = i + step
                if j >= n_scenes:
                    break
                if (
                    step > 1
                    and max_temporal_baseline_days is not None
                    and parsed_dates[i] is not None
                    and parsed_dates[j] is not None
                ):
                    dt_d = abs((parsed_dates[j] - parsed_dates[i]).days)  # type: ignore[operator]
                    if dt_d > float(max_temporal_baseline_days):
                        continue
                pairs.append((i, j))

    if not pairs:
        raise ValueError("No interferogram pairs generated for tops_stack.")

    # Per-pair: form & geocode each subswath -> merge subswaths -> Goldstein -> unwrap (rad)
    unwrapped_list: List[RasterProduct] = []
    for i, j in pairs:
        sw_geos: List[RasterProduct] = []
        for ps in prepared_swaths:
            zi_bursts = ps["flat_bursts_by_epoch"][i]
            zj_bursts = ps["flat_bursts_by_epoch"][j]
            pair_burst_ifgs = [zi * np.conj(zj) for zi, zj in zip(zi_bursts, zj_bursts)]
            pi_bursts = [np.abs(zi) ** 2 for zi in zi_bursts]
            pj_bursts = [np.abs(zj) ** 2 for zj in zj_bursts]

            ifg_deb, grid = deburst_tops(pair_burst_ifgs, ps["ref_swath"], ps["ref_bursts"])
            p1_deb, _ = deburst_tops(pi_bursts, ps["ref_swath"], ps["ref_bursts"])
            p2_deb, _ = deburst_tops(pj_bursts, ps["ref_swath"], ps["ref_bursts"])

            ifg_ml, coh_ml = multilook_complex_interferogram(
                ifg_deb, p1_deb, p2_deb, rg_looks=rg_looks, az_looks=az_looks, coh_window=coh_window
            )
            ml_grid = DeburstGrid(
                eta_start_s=grid.eta_start_s,
                azimuth_time_interval_s=grid.azimuth_time_interval_s,
                slant_range_time_s=grid.slant_range_time_s,
                range_sampling_rate_hz=grid.range_sampling_rate_hz,
                sample_offset=grid.sample_offset,
                n_lines=ifg_ml.shape[0],
                n_samples=ifg_ml.shape[1],
                rg_looks=max(1, int(rg_looks)),
                az_looks=max(1, int(az_looks)),
                burst_cut_rows=grid.burst_cut_rows,
            )
            sw_geos.append(
                geocode_tops(
                    ifg_ml,
                    ps["ref_swath"],
                    ml_grid,
                    dem_prod,
                    coherence=coh_ml,
                    output_crs=output_crs,
                    bounds=bounds,
                    geoid_offset_m=geoid_offset_m,
                    is_phase=True,
                    device=device,
                )
            )
        geo_ifg = merge_tops_subswaths(sw_geos, align_phase_offset=True) if len(sw_geos) > 1 else sw_geos[0]
        filt = insar.goldstein_filter(geo_ifg, alpha=float(filter_alpha), adaptive=True, device=device)
        unw = insar.phase_unwrap(filt, mode=unwrap_mode, cost=unwrap_cost, output_units="rad")
        unwrapped_list.append(unw)

    loop_qa: Optional[Dict[str, Any]] = None
    if len(pairs) >= 3:
        loop_qa = insar.network_loop_closure(unwrapped_list, pairs, remove_offset=True)

    ts = insar.sbas_timeseries(
        unwrapped_list,
        date_pairs=pairs,
        dates=dates_sorted,
        reference_point=reference_point,
        reference_lonlat=reference_lonlat,
        weighting="coherence",
    )

    if apply_aps_filter and len(dates_sorted) >= 4:
        ts = insar.spatiotemporal_filter(
            ts,
            spatial_sigma_px=spatial_sigma_px,
            temporal_sigma_days=temporal_sigma_days,
        )

    sw_names_used = [ps["sw_name"] for ps in prepared_swaths]
    ts.metadata.update(
        {
            "engine": "sarlab-native-tops-stack",
            "subswaths_merged": sw_names_used,
            "bursts_processed": (
                prepared_swaths[0]["ref_bursts"]
                if len(prepared_swaths) == 1
                else {ps["sw_name"]: ps["ref_bursts"] for ps in prepared_swaths}
            ),
            "date_pairs": [list(p) for p in pairs],
            "reference_date": ref_date_str,
            "esd_per_epoch": (
                esd_by_swath[sw_names_used[0]] if len(sw_names_used) == 1 else esd_by_swath
            ),
            "auto_orbit": bool(auto_orbit),
            "loop_closure": loop_qa,
            "rg_looks": max(1, int(rg_looks)),
            "az_looks": max(1, int(az_looks)),
            "topo_phase_removed": bool(remove_topo_phase),
        }
    )
    return ts


__all__ = [
    "DeburstGrid",
    "deburst_tops",
    "discover_s1_subswaths",
    "estimate_esd_shift",
    "geocode_tops",
    "match_tops_bursts",
    "merge_tops_subswaths",
    "multilook_complex_interferogram",
    "open_s1_tops_safe",
    "read_s1_burst",
    "resample_tops_burst",
    "tops_interferogram",
    "tops_stack",
]
