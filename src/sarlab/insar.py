"""Benchmarked native InSAR operators (s1tbx, MintPy, LiCSBAS, snaphu-py MCF)."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from .gpu import goldstein_patches_cuda, should_use_cuda
from .io import align_to_grid, load_gacos_ztd
from .types import (
    LOSGeometry,
    S1_ASCENDING,
    S1_DESCENDING,
    SENTINEL1_WAVELENGTH_M,
    RasterProduct,
    VectorProduct,
    array_stats,
)


def interferogram(
    reference: RasterProduct,
    secondary: Optional[RasterProduct] = None,
    coherence_window: int = 5,
    *,
    coherence: Optional[RasterProduct] = None,
    strict: bool = False,
) -> RasterProduct:
    """Compute wrapped phase ``[-π, π]`` and coherence ``γ`` (complex ``S1·S2*`` or real)."""
    from scipy import ndimage

    win = max(3, int(coherence_window))
    if win % 2 == 0:
        win += 1

    if secondary is not None:
        a1 = np.asarray(reference.array)
        a2 = align_to_grid(secondary, reference)
        has_pair = True
    elif reference.reference_array is not None:
        a1 = np.asarray(reference.reference_array)
        a2 = np.asarray(reference.array)
        has_pair = True
    else:
        a1 = np.asarray(reference.array)
        a2 = None
        has_pair = False

    coherence_source = "phasor_window"
    velocity_rewrap_warning = False
    warning_msg: Optional[str] = None
    if has_pair and a2 is not None:
        if np.iscomplexobj(a1) or np.iscomplexobj(a2):
            c1 = np.asarray(a1, dtype=np.complex128)
            c2 = np.asarray(a2, dtype=np.complex128)
            valid = np.isfinite(c1.real) & np.isfinite(c1.imag) & np.isfinite(c2.real) & np.isfinite(c2.imag)
            ifg = np.where(valid, c1 * np.conj(c2), 0.0 + 0.0j)
            phase = np.angle(ifg)
            p1_arr = np.where(valid, np.abs(c1) ** 2, 0.0)
            p2_arr = np.where(valid, np.abs(c2) ** 2, 0.0)
            n_pix = float(win * win)
            cnt = np.maximum(ndimage.uniform_filter(valid.astype(np.float64), size=win, mode="reflect") * n_pix, 1.0)
            nr = ndimage.uniform_filter(ifg.real, size=win, mode="reflect") * n_pix / cnt
            ni = ndimage.uniform_filter(ifg.imag, size=win, mode="reflect") * n_pix / cnt
            d1 = ndimage.uniform_filter(p1_arr, size=win, mode="reflect") * n_pix / cnt
            d2 = ndimage.uniform_filter(p2_arr, size=win, mode="reflect") * n_pix / cnt
            coh = np.clip(np.sqrt(nr * nr + ni * ni) / np.maximum(np.sqrt(d1 * d2), 1e-12), 0.0, 1.0)
            mode = "complex_slc_interferogram"
            coherence_source = "complex_slc"
        else:
            r1, r2 = np.asarray(a1, dtype=np.float64), np.asarray(a2, dtype=np.float64)
            valid = np.isfinite(r1) & np.isfinite(r2)
            phase = np.angle(np.exp(1j * (r2 - r1)))
            phasor = np.where(valid, np.exp(1j * np.nan_to_num(phase, nan=0.0)), 0.0)
            coh = np.clip(
                np.sqrt(
                    ndimage.uniform_filter(phasor.real, size=win) ** 2
                    + ndimage.uniform_filter(phasor.imag, size=win) ** 2
                ),
                0.0,
                1.0,
            )
            mode = "differential_phase"
            coherence_source = "phasor_window"
    else:
        r1 = np.asarray(a1, dtype=np.float64)
        valid = np.isfinite(r1)
        unit_text = str(reference.units or "").strip().lower()
        unit_attr = str(reference.metadata.get("unit_attr") or "").strip().lower()
        dataset_name = str(reference.metadata.get("dataset") or "").strip().lower()
        path_low = str(reference.product_path or "").strip().lower()
        looks_like_velocity = (
            "yr" in unit_text
            or "yr" in unit_attr
            or dataset_name == "velocity"
            or "vlos" in path_low
            or "velocity" in path_low
        )
        if looks_like_velocity:
            warning_msg = (
                "Input appears to be a velocity/displacement product, not complex SLCs or wrapped phase; "
                "rewrapping it produces synthetic fringes. Pass two complex SLCs to interferogram(slc1, slc2) "
                "or load real wrapped phase via sarlab.read_interferogram(phase_path, coherence_path)."
            )
            if strict:
                raise ValueError(warning_msg)
            warnings.warn(warning_msg, UserWarning, stacklevel=2)
            velocity_rewrap_warning = True

        wl = float(reference.s1_metadata.get("wavelength_m") or SENTINEL1_WAVELENGTH_M)
        scale = (4.0 * np.pi) / wl
        rng = float(np.nanpercentile(np.abs(r1), 98)) if valid.any() else 1.0
        phase = np.angle(np.exp(1j * (r1 if rng <= 2.0 * np.pi else scale * (r1 / 1000.0))))
        if reference.coherence is not None and reference.coherence.shape == r1.shape:
            coh = np.clip(np.asarray(reference.coherence, dtype=np.float64), 0.0, 1.0)
            coherence_source = "upstream_product"
        else:
            phasor = np.where(valid, np.exp(1j * np.nan_to_num(phase, nan=0.0)), 0.0)
            coh = np.clip(
                np.sqrt(
                    ndimage.uniform_filter(phasor.real, size=win) ** 2
                    + ndimage.uniform_filter(phasor.imag, size=win) ** 2
                ),
                0.0,
                1.0,
            )
            coherence_source = "phasor_window"
        mode = "single_raster_rewrap"

    if coherence is not None:
        coh_arg = align_to_grid(coherence, reference).astype(np.float64)
        coh_fin = np.isfinite(coh_arg)
        if coh_fin.any() and float(np.nanmax(coh_arg[coh_fin])) > 1.01:
            coh_arg = coh_arg / 255.0
        coh = np.clip(coh_arg, 0.0, 1.0)
        coherence_source = "argument"

    phase = np.asarray(phase, dtype=np.float64)
    phase[~valid] = np.nan
    coh[~valid] = np.nan
    mean_coh = round(float(np.nanmean(coh)), 4) if valid.any() else 0.0
    extra_meta: Dict[str, Any] = {
        "engine": "sarlab-insar",
        "mode": mode,
        "coherence_source": coherence_source,
        "mean_coherence": mean_coh,
        "stats": array_stats(phase),
    }
    if velocity_rewrap_warning and warning_msg is not None:
        extra_meta["velocity_rewrap_warning"] = True
        extra_meta["warning"] = warning_msg
    return reference.with_array(
        phase,
        units="rad",
        coherence=coh,
        keep_reference=False,
        **extra_meta,
    )


def topo_phase_removal(
    ifg: RasterProduct,
    dem: RasterProduct,
    perp_baseline_m: float = 100.0,
    slant_range_m: float = 850000.0,
    incidence_angle_deg: Optional[float] = None,
) -> RasterProduct:
    """Subtract DEM-simulated topographic phase from a wrapped interferogram."""
    phase = np.asarray(ifg.array, dtype=np.float64)
    dem_grid = align_to_grid(dem, ifg).astype(np.float64)
    inc = float(incidence_angle_deg or ifg.s1_metadata.get("incidenceAngleMidSwath") or 39.0)
    wl = float(ifg.s1_metadata.get("wavelength_m") or SENTINEL1_WAVELENGTH_M)
    sin_inc = max(float(np.sin(np.deg2rad(inc))), 0.1)

    phi_topo = -(4.0 * np.pi / wl) * (float(perp_baseline_m) / (float(slant_range_m) * sin_inc)) * dem_grid
    hoa = (wl * float(slant_range_m) * sin_inc) / max(2.0 * abs(float(perp_baseline_m)), 1e-6)
    valid = np.isfinite(phase) & np.isfinite(dem_grid)
    residual = np.angle(np.exp(1j * (np.nan_to_num(phase, nan=0.0) - np.nan_to_num(phi_topo, nan=0.0))))
    residual[~valid] = np.nan
    return ifg.with_array(
        residual,
        units="rad",
        engine="sarlab-topo-removal",
        height_of_ambiguity_m=round(float(hoa), 2),
        mean_dem_m=round(float(np.nanmean(dem_grid[valid])), 2) if valid.any() else 0.0,
        stats=array_stats(residual),
    )


def goldstein_filter(
    ifg: RasterProduct,
    alpha: float = 0.75,
    adaptive: bool = True,
    fft_size: int = 64,
    device: str = "auto",
) -> RasterProduct:
    """Baran-Goldstein (2003) coherence-adaptive 2-D FFT spectral phase filter."""
    from scipy.fft import fft2, ifft2

    phase = np.asarray(ifg.array, dtype=np.float64)
    valid = np.isfinite(phase)
    alpha_max = max(0.0, min(1.0, float(alpha)))
    coh = ifg.coherence
    use_adaptive = bool(adaptive and coh is not None and coh.shape == phase.shape)

    h, w = phase.shape
    patch = max(8, min(int(fft_size), h, w))
    step = max(4, patch // 2)
    phasor = np.where(valid, np.exp(1j * np.nan_to_num(phase, nan=0.0)), 0.0)

    rows = list(range(0, max(1, h - patch + 1), step))
    cols = list(range(0, max(1, w - patch + 1), step))
    if rows[-1] != h - patch:
        rows.append(max(0, h - patch))
    if cols[-1] != w - patch:
        cols.append(max(0, w - patch))

    if should_use_cuda(device):
        out, mean_alpha = goldstein_patches_cuda(phasor, coh, rows, cols, patch, alpha_max, use_adaptive)
        compute_backend = "torch-cuda"
    else:
        acc = np.zeros((h, w), dtype=np.complex128)
        wt = np.zeros((h, w), dtype=np.float64)
        win1d = np.hanning(patch)
        win2d = np.outer(win1d, win1d) + 1e-6
        alphas_used: List[float] = []
        for r0 in rows:
            for c0 in cols:
                blk = phasor[r0 : r0 + patch, c0 : c0 + patch]
                if use_adaptive and coh is not None:
                    cb = coh[r0 : r0 + patch, c0 : c0 + patch]
                    cf = cb[np.isfinite(cb)]
                    mg = float(np.mean(cf)) if cf.size > 0 else 0.5
                    a_eff = float(np.clip(1.0 - mg, 0.05, alpha_max))
                else:
                    a_eff = alpha_max
                alphas_used.append(a_eff)
                spec = fft2(blk)
                mag = np.abs(spec)
                mm = float(np.max(mag))
                filt_blk = ifft2(spec * np.power(mag / mm, a_eff)) if mm > 1e-12 else blk
                acc[r0 : r0 + patch, c0 : c0 + patch] += filt_blk * win2d
                wt[r0 : r0 + patch, c0 : c0 + patch] += win2d

        out = np.angle(acc / np.maximum(wt, 1e-12))
        mean_alpha = float(np.mean(alphas_used)) if alphas_used else alpha_max
        compute_backend = "scipy-cpu"

    out[~valid] = np.nan
    return ifg.with_array(
        out,
        units="rad",
        engine="sarlab-baran-goldstein",
        compute_backend=compute_backend,
        alpha=alpha_max,
        adaptive=use_adaptive,
        mean_alpha_applied=round(mean_alpha, 4),
        patch_size=patch,
        stats=array_stats(out),
    )


def count_phase_residues(
    wrapped: np.ndarray, valid: Optional[np.ndarray] = None
) -> Tuple[int, int]:
    """Count positive and negative 2x2 closed-loop phase residues."""
    arr = np.asarray(wrapped, dtype=np.float64)
    v = np.isfinite(arr) if valid is None else (np.asarray(valid, dtype=bool) & np.isfinite(arr))
    if arr.shape[0] < 2 or arr.shape[1] < 2:
        return 0, 0
    arr0 = np.nan_to_num(arr, nan=0.0)
    qv = v[:-1, :-1] & v[:-1, 1:] & v[1:, 1:] & v[1:, :-1]
    d1 = np.angle(np.exp(1j * (arr0[:-1, 1:] - arr0[:-1, :-1])))
    d2 = np.angle(np.exp(1j * (arr0[1:, 1:] - arr0[:-1, 1:])))
    d3 = np.angle(np.exp(1j * (arr0[1:, :-1] - arr0[1:, 1:])))
    d4 = np.angle(np.exp(1j * (arr0[:-1, :-1] - arr0[1:, :-1])))
    charge = np.rint((d1 + d2 + d3 + d4) / (2.0 * np.pi))
    return int(np.sum(qv & (charge > 0))), int(np.sum(qv & (charge < 0)))


def _solve_dct_poisson(rho: np.ndarray) -> np.ndarray:
    from scipy.fft import dctn, idctn

    h, w = rho.shape
    dct_rho = dctn(rho, type=2, norm="ortho")
    iy = np.arange(h)[:, None]
    ix = np.arange(w)[None, :]
    denom = 2.0 * np.cos(np.pi * ix / max(1, w)) + 2.0 * np.cos(np.pi * iy / max(1, h)) - 4.0
    dct_phi = np.zeros_like(dct_rho)
    nz = np.abs(denom) > 1e-12
    dct_phi[nz] = dct_rho[nz] / denom[nz]
    return idctn(dct_phi, type=2, norm="ortho")


def phase_unwrap(
    ifg: RasterProduct,
    mode: str = "auto",
    coherence_threshold: float = 0.25,
    congruence: bool = True,
    mask_low_coherence: bool = True,
    output_units: str = "rad",
    max_iterations: int = 40,
    tolerance: float = 1e-4,
    nlooks: float = 5.0,
    cost: str = "smooth",
) -> RasterProduct:
    """Unwrap phase via pure-C Stanford ``snaphu`` MCF or Coherence-Weighted PCG."""
    raw = np.asarray(ifg.array, dtype=np.float64)
    valid = np.isfinite(raw)
    wrapped = np.nan_to_num(raw, nan=0.0)
    h, w = wrapped.shape

    pos_res, neg_res = count_phase_residues(wrapped, valid)
    total_res = pos_res + neg_res

    has_coh = ifg.coherence is not None and ifg.coherence.shape == wrapped.shape
    coh_arr = (
        np.clip(np.nan_to_num(np.asarray(ifg.coherence, dtype=np.float64), nan=0.0), 0.0, 1.0)
        if has_coh
        else np.ones_like(wrapped)
    )
    unwrap_mode = mode.strip().lower()
    snaphu_cost = str(cost or "smooth").strip().lower()
    pcg_iters = 0
    used_snaphu = False

    if unwrap_mode in ("snaphu", "auto"):
        try:
            import snaphu as _snaphu  # type: ignore

            igram_c64 = np.where(valid, np.exp(1j * wrapped), 0.0).astype(np.complex64)
            corr_f32 = np.clip(coh_arr, 1e-3, 1.0).astype(np.float32)
            unw_raw, _conn = _snaphu.unwrap(
                igram_c64,
                corr_f32,
                nlooks=float(nlooks),
                cost=snaphu_cost,
                mask=valid,
            )
            unwrapped = np.asarray(unw_raw, dtype=np.float64)
            engine = "snaphu-py-mcf"
            used_snaphu = True
        except ImportError:
            if unwrap_mode == "snaphu":
                raise ImportError("snaphu is not installed. Run: pip install 'sarlab[mcf]'")
            unwrap_mode = "weighted-pcg"

    if not used_snaphu:
        def _div_neg(fx: np.ndarray, fy: np.ndarray) -> np.ndarray:
            div = np.zeros_like(wrapped)
            if w > 1:
                div[:, 0] -= fx[:, 0]
                if w > 2:
                    div[:, 1:-1] -= fx[:, 1:] - fx[:, :-1]
                div[:, -1] += fx[:, -1]
            if h > 1:
                div[0, :] -= fy[0, :]
                if h > 2:
                    div[1:-1, :] -= fy[1:, :] - fy[:-1, :]
                div[-1, :] += fy[-1, :]
            return div

        dx = np.angle(np.exp(1j * (wrapped[:, 1:] - wrapped[:, :-1])))
        dy = np.angle(np.exp(1j * (wrapped[1:, :] - wrapped[:-1, :])))

        if "dct" in unwrap_mode and "pcg" not in unwrap_mode and "weighted" not in unwrap_mode:
            phi = _solve_dct_poisson(-_div_neg(dx, dy))
            engine = "sarlab-dct-poisson"
        else:
            if has_coh:
                pw = np.where(valid & (coh_arr >= coherence_threshold), coh_arr ** 2, 0.0)
                if np.count_nonzero(pw) < max(4, int(0.05 * np.count_nonzero(valid))):
                    pw = np.where(valid, np.maximum(coh_arr ** 2, 1e-3), 0.0)
            else:
                pw = np.where(valid, 1.0, 0.0)

            wx = np.minimum(pw[:, :-1], pw[:, 1:])
            wy = np.minimum(pw[:-1, :], pw[1:, :])
            b = _div_neg(wx * dx, wy * dy)
            b_norm = float(np.linalg.norm(b))
            phi = np.zeros_like(wrapped)

            if b_norm > 1e-12:
                r = b.copy()
                z = -_solve_dct_poisson(r)
                z -= np.mean(z)
                p = z.copy()
                rz_old = float(np.sum(r * z))
                for it in range(1, max(1, int(max_iterations)) + 1):
                    pcg_iters = it
                    ap = _div_neg(wx * (p[:, 1:] - p[:, :-1]), wy * (p[1:, :] - p[:-1, :]))
                    pap = float(np.sum(p * ap))
                    if pap <= 1e-18 or rz_old <= 1e-18:
                        break
                    a_step = rz_old / pap
                    phi = phi + a_step * p
                    r = r - a_step * ap
                    if float(np.linalg.norm(r)) / b_norm < tolerance:
                        break
                    z = -_solve_dct_poisson(r)
                    z -= np.mean(z)
                    rz_new = float(np.sum(r * z))
                    if rz_new <= 1e-18:
                        break
                    p = z + (rz_new / rz_old) * p
                    rz_old = rz_new
            engine = "sarlab-weighted-pcg"

        unwrapped = (wrapped + 2.0 * np.pi * np.round((phi - wrapped) / (2.0 * np.pi))) if congruence else phi

    out_valid = valid.copy()
    if has_coh and mask_low_coherence:
        above = valid & (coh_arr >= coherence_threshold)
        if np.count_nonzero(above) >= 0.1 * max(1, np.count_nonzero(valid)):
            out_valid &= coh_arr >= coherence_threshold

    wl = float(ifg.s1_metadata.get("wavelength_m") or SENTINEL1_WAVELENGTH_M)
    if output_units.lower() == "mm":
        out_arr = unwrapped * (wl * 1000.0) / (4.0 * np.pi)
        units = "mm"
    else:
        out_arr = unwrapped
        units = "rad"

    out_arr[~out_valid] = np.nan
    unw_meta: Dict[str, Any] = {
        "engine": engine,
        "total_residues": total_res,
        "positive_residues": pos_res,
        "negative_residues": neg_res,
        "pcg_iterations": pcg_iters,
        "congruent": bool(congruence or used_snaphu),
        "stats": array_stats(out_arr),
    }
    if used_snaphu:
        unw_meta["snaphu_cost"] = snaphu_cost
    return ifg.with_array(
        out_arr,
        units=units,
        **unw_meta,
    )


def loop_closure_check(
    ifg12: RasterProduct,
    ifg23: RasterProduct,
    ifg13: RasterProduct,
    tolerance_rad: float = 1.5,
    *,
    remove_offset: bool = True,
) -> RasterProduct:
    """LiCSBAS / MintPy triangle loop-closure QA: ``φ12 + φ23 − φ13 = 2πk``."""
    p12 = np.asarray(ifg12.array, dtype=np.float64)
    p23 = align_to_grid(ifg23, ifg12).astype(np.float64)
    p13 = align_to_grid(ifg13, ifg12).astype(np.float64)
    wl = float(ifg12.s1_metadata.get("wavelength_m") or SENTINEL1_WAVELENGTH_M)
    if ifg12.units.lower() == "mm":
        sc = (4.0 * np.pi) / (wl * 1000.0)
        p12, p23, p13 = p12 * sc, p23 * sc, p13 * sc

    valid = np.isfinite(p12) & np.isfinite(p23) & np.isfinite(p13)
    raw_closure = np.full_like(p12, np.nan)
    raw_closure[valid] = p12[valid] + p23[valid] - p13[valid]
    ref_offset = float(np.median(raw_closure[valid])) if (remove_offset and valid.any()) else 0.0
    closure = np.full_like(p12, np.nan)
    closure[valid] = raw_closure[valid] - ref_offset
    n_cyc = np.rint(np.nan_to_num(closure, nan=0.0) / (2.0 * np.pi))
    bad = valid & ((np.abs(n_cyc) >= 1.0) | (np.abs(closure) > float(tolerance_rad)))
    vc, bc = int(np.sum(valid)), int(np.sum(bad))
    pct = round(100.0 * bc / vc, 3) if vc > 0 else 0.0
    rms = round(float(np.sqrt(np.mean(closure[valid] ** 2))), 6) if vc > 0 else 0.0
    return ifg12.with_array(
        closure,
        units="rad",
        engine="sarlab-loop-closure",
        rms_closure_rad=rms,
        reference_offset_rad=round(ref_offset, 6),
        offset_removed=bool(remove_offset),
        nonzero_ambiguity_pixels=bc,
        nonzero_ambiguity_pct=pct,
        passed=bool(pct < 5.0),
        stats=array_stats(closure),
    )


def atmospheric_correction(
    product: RasterProduct,
    dem: Optional[RasterProduct] = None,
    method: str = "auto",
    poly_order: int = 1,
    corr_threshold: float = 0.3,
    primary_ztd: Optional[Union[str, Path]] = None,
    secondary_ztd: Optional[Union[str, Path]] = None,
    incidence_angle_deg: Optional[float] = None,
    force: bool = False,
) -> RasterProduct:
    """MintPy Doin (2009) phase-elevation regression, planar ramp, or GACOS ZTD correction."""
    from scipy import linalg

    data = np.asarray(product.array, dtype=np.float64)
    valid = np.isfinite(data)
    std_before = float(np.std(data[valid])) if valid.any() else 0.0
    mode = method.strip().lower()
    inc = float(incidence_angle_deg or product.s1_metadata.get("incidenceAngleMidSwath") or 39.0)

    if mode == "gacos":
        if not primary_ztd or not secondary_ztd:
            raise ValueError("GACOS correction requires primary_ztd and secondary_ztd paths.")
        p_arr, p_tf = load_gacos_ztd(primary_ztd)
        s_arr, s_tf = load_gacos_ztd(secondary_ztd)
        p_g = align_to_grid(RasterProduct(array=p_arr, transform=p_tf, crs="EPSG:4326"), product)
        s_g = align_to_grid(RasterProduct(array=s_arr, transform=s_tf, crs="EPSG:4326"), product)
        wl = float(product.s1_metadata.get("wavelength_m") or SENTINEL1_WAVELENGTH_M)
        cos_inc = max(float(np.cos(np.deg2rad(inc))), 0.1)
        delay_rad = (4.0 * np.pi / wl) * ((p_g - s_g) / cos_inc)
        corr = data - delay_rad
        corr[~valid] = np.nan
        return product.with_array(
            corr,
            engine="sarlab-gacos",
            method_applied="gacos",
            std_before=round(std_before, 6),
            std_after=round(float(np.std(corr[valid])) if valid.any() else 0.0, 6),
            stats=array_stats(corr),
        )

    is_inverted_velocity = (
        str(product.metadata.get("dataset") or "").strip().lower() == "velocity"
        or "yr" in str(product.metadata.get("unit_attr") or product.units or "").strip().lower()
    )
    if is_inverted_velocity and mode == "auto" and dem is None and not force:
        return product.with_array(
            data.copy(),
            engine="sarlab-atmospheric",
            method_applied="skipped_inverted_velocity",
            is_detrended_residual=False,
            used_dem=False,
            dem_phase_corr=None,
            skipped_reason=(
                "Input is already an inverted velocity product (mm/yr); "
                "pass method='linear_ramp' or force=True to explicitly detrend a planar ramp."
            ),
            std_before=round(std_before, 6),
            std_after=round(std_before, 6),
            stats=array_stats(data),
        )

    h, w = data.shape
    yy, xx = np.mgrid[0:h, 0:w]
    xn = (xx - (w - 1) / 2.0) / max((w - 1) / 2.0, 1.0)
    yn = (yy - (h - 1) / 2.0) / max((h - 1) / 2.0, 1.0)
    wts = (
        np.clip(np.nan_to_num(product.coherence, nan=0.0), 0.1, 1.0)
        if product.coherence is not None and product.coherence.shape == data.shape
        else np.ones_like(data)
    )

    cols = [np.ones(data.size), xn.ravel(), yn.ravel()]
    dem_corr = None
    used_dem = False
    method_applied = "linear_ramp"
    explicit_elevation = mode in ("doin_elevation", "phase_elevation", "elevation")
    if explicit_elevation and dem is None:
        raise ValueError("method='doin_elevation' requires a DEM RasterProduct.")

    if dem is not None and mode != "linear_ramp":
        dem_grid = align_to_grid(dem, product).astype(np.float64)
        dem_los = dem_grid / max(float(np.cos(np.deg2rad(inc))), 0.1)
        mask = valid & np.isfinite(dem_los)
        if int(np.sum(mask)) > 10 and float(np.std(dem_los[mask])) > 1e-9 and float(np.std(data[mask])) > 1e-9:
            dem_corr = float(abs(np.corrcoef(dem_los[mask], data[mask])[0, 1]))
            if explicit_elevation or dem_corr >= float(corr_threshold):
                d_flat = np.nan_to_num(dem_los, nan=0.0).ravel()
                for o in range(1, max(1, min(3, int(poly_order))) + 1):
                    cols.append(d_flat ** o)
                valid = mask
                used_dem = True
                method_applied = "phase_elevation_and_ramp"

    a_full = np.column_stack(cols)
    vi = valid.ravel()
    ws = np.sqrt(wts.ravel()[vi])[:, None]
    coeffs, *_ = linalg.lstsq(a_full[vi] * ws, data.ravel()[vi] * ws[:, 0], cond=1e-6)
    corr = data - (a_full @ coeffs).reshape(h, w)
    corr[~valid] = np.nan
    return product.with_array(
        corr,
        engine="sarlab-atmospheric",
        method_applied=method_applied,
        is_detrended_residual=True,
        product_role="detrended_residual",
        used_dem=used_dem,
        dem_phase_corr=round(dem_corr, 4) if dem_corr is not None else None,
        coeffs=[round(float(c), 6) for c in coeffs],
        std_before=round(std_before, 6),
        std_after=round(float(np.std(corr[valid])) if valid.any() else 0.0, 6),
        stats=array_stats(corr),
    )


def sbas_invert(
    interferograms: List[RasterProduct],
    date_pairs: Optional[List[Tuple[int, int]]] = None,
    dt_days: float = 12.0,
) -> RasterProduct:
    """MintPy-matched SBAS minimum-norm velocity SVD inversion + temporal coherence."""
    from scipy import linalg

    if not interferograms:
        raise ValueError("sbas_invert requires at least 1 interferogram.")
    if len(interferograms) == 1:
        p = interferograms[0]
        return p.with_array(p.array.copy(), engine="sarlab-sbas-stats", stats=array_stats(p.array))

    ref = interferograms[0]
    stack = np.stack([np.asarray(ref.array, dtype=np.float64)] + [align_to_grid(u, ref).astype(np.float64) for u in interferograms[1:]], axis=0)
    m, h, w = stack.shape
    wl = float(ref.s1_metadata.get("wavelength_m") or SENTINEL1_WAVELENGTH_M)
    if ref.units.lower() == "mm":
        stack_mm = stack
        stack_rad = stack * (4.0 * np.pi) / (wl * 1000.0)
    else:
        stack_rad = stack
        stack_mm = stack * (wl * 1000.0) / (4.0 * np.pi)

    pairs = list(date_pairs) if date_pairs and len(date_pairs) == m else [(i, i + 1) for i in range(m)]
    num_int = max(1, max(max(a, b) for a, b in pairs))
    dt_yr = float(dt_days) / 365.25
    b_mat = np.zeros((m, num_int), dtype=np.float64)
    for row_i, (a, b) in enumerate(pairs):
        lo, hi = min(a, b), max(a, b)
        b_mat[row_i, lo:hi] = (1.0 if b >= a else -1.0) * dt_yr

    y = stack_mm.reshape(m, -1)
    valid_px = np.all(np.isfinite(y), axis=0)
    vel_flat = np.full(h * w, np.nan, dtype=np.float64)
    tcoh_flat = np.full(h * w, np.nan, dtype=np.float64)
    if np.any(valid_px):
        v_rates, *_ = linalg.lstsq(b_mat, y[:, valid_px], cond=1e-5)
        vel_flat[valid_px] = np.mean(v_rates, axis=0)
        resid_rad = stack_rad.reshape(m, -1)[:, valid_px] - (b_mat @ v_rates) * (4.0 * np.pi) / (wl * 1000.0)
        tcoh_flat[valid_px] = np.abs(np.mean(np.exp(1j * resid_rad), axis=0))

    vel_map = vel_flat.reshape(h, w)
    tcoh_map = tcoh_flat.reshape(h, w)
    return ref.with_array(
        vel_map,
        units="mm/yr",
        coherence=tcoh_map,
        engine="sarlab-sbas-svd",
        sbas_network_pairs=len(pairs),
        mean_temporal_coherence=round(float(np.nanmean(tcoh_map)), 4) if np.any(valid_px) else 0.0,
        stats=array_stats(vel_map),
    )


def los_decompose(
    ascending: RasterProduct,
    descending: RasterProduct,
    geom_asc: Optional[LOSGeometry] = None,
    geom_desc: Optional[LOSGeometry] = None,
    output_component: str = "vertical",
    sigma_los_mm_yr: float = 3.0,
) -> RasterProduct:
    """MintPy-verified ascending + descending 2-D ENU inversion with formal covariance."""
    ga = geom_asc or S1_ASCENDING
    gd = geom_desc or S1_DESCENDING
    asc = np.asarray(ascending.array, dtype=np.float64)
    desc = align_to_grid(descending, ascending).astype(np.float64)

    ea, _na, ua = ga.unit_vector()
    ed, _nd, ud = gd.unit_vector()
    det = ua * ed - ea * ud
    if abs(det) < 1e-4:
        raise ValueError("Ascending and descending geometries are ill-conditioned for 2-D decomposition.")

    valid = np.isfinite(asc) & np.isfinite(desc)
    d_u = np.where(valid, (ed * asc - ea * desc) / det, np.nan)
    d_e = np.where(valid, (-ud * asc + ua * desc) / det, np.nan)
    sigma_u = float(sigma_los_mm_yr) * np.sqrt(ed * ed + ea * ea) / abs(det)
    sigma_e = float(sigma_los_mm_yr) * np.sqrt(ud * ud + ua * ua) / abs(det)

    comp = "east_mm_yr" if output_component.strip().lower() == "east" else "vertical_mm_yr"
    out = d_e if comp == "east_mm_yr" else d_u
    return ascending.with_array(
        out,
        units="mm/yr",
        keep_coherence=False,
        engine="sarlab-los-decomposition",
        component=comp,
        vertical_std_mm_yr=round(float(sigma_u), 4),
        east_std_mm_yr=round(float(sigma_e), 4),
        stats=array_stats(out),
    )


def ps_extract(
    product: RasterProduct,
    coherence_threshold: float = 0.7,
    max_points: int = 5000,
) -> VectorProduct:
    """Extract coherent Persistent Scatterers as GeoJSON (UNIT-aware ``m/yr → mm/yr``)."""
    from rasterio.transform import Affine

    arr = np.asarray(product.array, dtype=np.float64)
    raw_units = str(product.units or "").strip()
    unit_low = (raw_units or str(product.metadata.get("unit_attr") or "")).strip().lower()
    converted_from_units: Optional[str] = None
    if "rad" in unit_low:
        wl = float(product.s1_metadata.get("wavelength_m") or SENTINEL1_WAVELENGTH_M)
        vel_mm = arr * (wl * 1000.0) / (4.0 * np.pi)
        converted_from_units = "rad"
    elif "mm" in unit_low:
        vel_mm = arr
    elif "m" in unit_low:
        vel_mm = arr * 1000.0
    else:
        fin = arr[np.isfinite(arr)]
        vel_mm = arr * 1000.0 if (fin.size > 0 and float(np.max(np.abs(fin))) <= 5.0) else arr

    upstream_engine = str(product.metadata.get("engine") or "").lower()
    wrapped_phase_warning = upstream_engine in (
        "sarlab-insar",
        "sarlab-baran-goldstein",
        "sarlab-topo-removal",
    )

    if product.coherence is not None and product.coherence.shape == arr.shape:
        coh = np.asarray(product.coherence, dtype=np.float64)
        mask = np.isfinite(vel_mm) & np.isfinite(coh) & (coh >= float(coherence_threshold))
    else:
        coh = np.ones_like(vel_mm)
        mask = np.isfinite(vel_mm) & (np.abs(vel_mm) < 500.0)

    rows, cols = np.where(mask)
    n_candidates = int(rows.size)
    coh_vals = coh[rows, cols] if n_candidates > 0 else np.empty(0, dtype=np.float64)
    is_synthetic_flat = (
        product.metadata.get("coherence_source") == "phasor_window"
        and coh_vals.size > 0
        and float(np.percentile(coh_vals, 5)) >= 0.999
    )
    has_real_coh = bool(coh_vals.size > 1 and float(np.ptp(coh_vals)) > 1e-4 and not is_synthetic_flat)
    target = max(1, int(max_points))
    sampling_method = "all_candidates"

    if n_candidates > target:
        r0, r1 = int(rows.min()), int(rows.max())
        c0, c1 = int(cols.min()), int(cols.max())
        span_r = max(1, r1 - r0 + 1)
        span_c = max(1, c1 - c0 + 1)

        def _pick_stratified(n_cells_target: float) -> Tuple[np.ndarray, np.ndarray]:
            ny = max(1, int(np.floor(np.sqrt(max(1.0, n_cells_target) * span_r / span_c))))
            nx = max(1, int(np.floor(max(1.0, n_cells_target) / ny)))
            cr = np.minimum(((rows - r0) * ny) // span_r, ny - 1)
            cc = np.minimum(((cols - c0) * nx) // span_c, nx - 1)
            cell_id = cr * nx + cc
            r_center = r0 + (cr + 0.5) * (span_r / ny)
            c_center = c0 + (cc + 0.5) * (span_c / nx)
            dist2 = ((rows - r_center) / max(span_r / ny, 1.0)) ** 2 + (
                (cols - c_center) / max(span_c / nx, 1.0)
            ) ** 2
            score = (coh_vals - 1e-4 * dist2) if has_real_coh else (-dist2)
            order = np.lexsort((-score, cell_id))
            _, first_idx = np.unique(cell_id[order], return_index=True)
            return order[first_idx], score

        fill_ratio = max(0.05, min(1.0, n_candidates / float(span_r * span_c)))
        n_cells_target = target / fill_ratio
        chosen, _score = _pick_stratified(n_cells_target)
        if chosen.size < int(0.85 * target) and chosen.size < n_candidates:
            n_cells_target = n_cells_target * (target / max(1, chosen.size))
            chosen, _score = _pick_stratified(n_cells_target)
        if chosen.size > target:
            if has_real_coh:
                rank = np.argsort(-coh_vals[chosen], kind="stable")[:target]
                chosen = chosen[rank]
            else:
                chosen = chosen[np.linspace(0, chosen.size - 1, target, dtype=int)]
        rows, cols = rows[chosen], cols[chosen]
        sampling_method = "2d_stratified_coherence" if has_real_coh else "2d_stratified_grid"

    aff = Affine.from_gdal(*product.transform)
    feats = []
    for r, c in zip(rows, cols):
        lon, lat = aff @ (float(c) + 0.5, float(r) + 0.5)
        feats.append({
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [round(float(lon), 6), round(float(lat), 6)]},
            "properties": {
                "velocity_mm_yr": round(float(vel_mm[r, c]), 4),
                "coherence": round(float(coh[r, c]), 4),
                "row": int(r),
                "col": int(c),
            },
        })

    if rows.size > 0:
        sel_vel = vel_mm[rows, cols]
        sel_coh = coh[rows, cols]
        ps_stats: Dict[str, Any] = {
            "velocity_min_mm_yr": round(float(np.min(sel_vel)), 4),
            "velocity_max_mm_yr": round(float(np.max(sel_vel)), 4),
            "velocity_mean_mm_yr": round(float(np.mean(sel_vel)), 4),
            "velocity_std_mm_yr": round(float(np.std(sel_vel)), 4),
            "coherence_min": round(float(np.min(sel_coh)), 4),
            "coherence_max": round(float(np.max(sel_coh)), 4),
            "coherence_mean": round(float(np.mean(sel_coh)), 4),
        }
    else:
        ps_stats = {}

    vec_meta: Dict[str, Any] = {
        "engine": "sarlab-ps-insar",
        "coherence_threshold": float(coherence_threshold),
        "sampling_method": sampling_method,
        "candidates_passing_threshold": n_candidates,
        "coherence_is_uniform": not has_real_coh,
        "wrapped_phase_warning": wrapped_phase_warning,
        "stats": ps_stats,
    }
    if converted_from_units is not None:
        vec_meta["converted_from_units"] = converted_from_units
    if wrapped_phase_warning:
        vec_meta["warning"] = (
            "PS-Extraction received wrapped phase (rad) before Phase-Unwrap; "
            "converted to mm via radar wavelength, but run Phase-Unwrap first for accurate deformation velocities."
        )

    return VectorProduct(
        geojson={"type": "FeatureCollection", "features": feats},
        crs=product.crs,
        metadata=vec_meta,
    )


__all__ = [
    "atmospheric_correction",
    "count_phase_residues",
    "goldstein_filter",
    "interferogram",
    "loop_closure_check",
    "los_decompose",
    "phase_unwrap",
    "ps_extract",
    "sbas_invert",
    "topo_phase_removal",
]
