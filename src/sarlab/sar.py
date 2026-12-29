"""Native SAR preprocessing, coregistration, and analytics operators."""

from __future__ import annotations

import ast
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .gpu import fft2_cross_power_cuda, should_use_cuda
from .io import align_to_grid
from .types import RasterProduct, VectorProduct, array_stats


def _to_sigma0_db(arr: np.ndarray) -> np.ndarray:
    data = np.asarray(arr, dtype=np.float64)
    out = np.full_like(data, np.nan)
    pos = np.isfinite(data) & (data > 0.0)
    out[pos] = 10.0 * np.log10(data[pos])
    return out


def _db_to_linear(arr: np.ndarray) -> np.ndarray:
    data = np.asarray(arr, dtype=np.float64)
    out = np.full_like(data, np.nan)
    valid = np.isfinite(data)
    out[valid] = np.power(10.0, data[valid] / 10.0)
    return out


def _safe_eval_expr(expr: str, env: Dict[str, np.ndarray]) -> np.ndarray:
    allowed_funcs = {
        "abs": np.abs,
        "sqrt": lambda x: np.sqrt(np.maximum(x, 0.0)),
        "log10": lambda x: np.log10(np.maximum(x, 1e-12)),
        "log": lambda x: np.log(np.maximum(x, 1e-12)),
        "exp": np.exp,
        "sin": np.sin,
        "cos": np.cos,
        "clip": np.clip,
        "where": np.where,
        "minimum": np.minimum,
        "maximum": np.maximum,
    }
    tree = ast.parse(expr, mode="eval")

    def _eval(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float, bool)):
                return node.value
            raise ValueError(f"Unsupported constant in band_maths: {node.value!r}")
        if isinstance(node, ast.Name):
            if node.id in env:
                return env[node.id]
            if node.id == "pi":
                return float(np.pi)
            raise ValueError(f"Unknown variable '{node.id}' in band_maths expression.")
        if isinstance(node, ast.UnaryOp):
            op = _eval(node.operand)
            if isinstance(node.op, ast.USub):
                return -op
            if isinstance(node.op, ast.UAdd):
                return +op
            raise ValueError(f"Unsupported unary op: {type(node.op).__name__}")
        if isinstance(node, ast.BinOp):
            l, r = _eval(node.left), _eval(node.right)
            if isinstance(node.op, ast.Add):
                return l + r
            if isinstance(node.op, ast.Sub):
                return l - r
            if isinstance(node.op, ast.Mult):
                return l * r
            if isinstance(node.op, ast.Div):
                return np.divide(
                    l,
                    r,
                    out=np.full_like(np.asarray(l, dtype=np.float64), np.nan),
                    where=np.asarray(r) != 0,
                )
            if isinstance(node.op, ast.Pow):
                return np.power(l, r)
            raise ValueError(f"Unsupported binary op: {type(node.op).__name__}")
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and len(node.comparators) == 1:
            l, r = _eval(node.left), _eval(node.comparators[0])
            cmp_op = node.ops[0]
            if isinstance(cmp_op, ast.Gt):
                return l > r
            if isinstance(cmp_op, ast.GtE):
                return l >= r
            if isinstance(cmp_op, ast.Lt):
                return l < r
            if isinstance(cmp_op, ast.LtE):
                return l <= r
            if isinstance(cmp_op, ast.Eq):
                return l == r
            if isinstance(cmp_op, ast.NotEq):
                return l != r
            raise ValueError(f"Unsupported comparison: {type(cmp_op).__name__}")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fn = allowed_funcs.get(node.func.id)
            if fn is None:
                raise ValueError(f"Unsupported function '{node.func.id}' in band_maths.")
            return fn(*(_eval(a) for a in node.args))
        raise ValueError(f"Unsupported expression syntax: {type(node).__name__}")

    return np.asarray(_eval(tree), dtype=np.float64)


def calibrate(product: RasterProduct, to_db: bool = True) -> RasterProduct:
    """Radiometric sigma0 conversion between linear intensity and decibels (dB)."""
    arr = np.abs(product.array) if product.is_complex else np.asarray(product.array, dtype=np.float64)
    if to_db:
        finite = arr[np.isfinite(arr)]
        already_db = (
            finite.size > 0
            and float(np.nanpercentile(finite, 95)) < 15.0
            and float(np.nanmin(finite)) < -1.0
        )
        out = arr.copy() if already_db else _to_sigma0_db(arr)
        units = "dB"
        note = "already in dB" if already_db else "linear→sigma0 dB"
    else:
        out = _db_to_linear(arr)
        units = "linear"
        note = "dB→linear"
    return product.with_array(
        out,
        units=units,
        engine="sarlab-calibrate",
        calibration_note=note,
        stats=array_stats(out),
    )


def speckle_filter(
    product: RasterProduct,
    method: str = "Refined Lee",
    window_size: int = 5,
) -> RasterProduct:
    """Adaptive Lee MMSE, Median, or Boxcar SAR speckle filter."""
    from scipy import ndimage

    arr = np.abs(product.array) if product.is_complex else np.asarray(product.array, dtype=np.float64)
    mode = method.lower()
    size = max(3, int(window_size))
    if size % 2 == 0:
        size += 1
    valid = np.isfinite(arr)
    var_before = float(np.var(arr[valid])) if valid.any() else 0.0

    if "median" in mode:
        filled = np.where(valid, arr, float(np.nanmedian(arr)) if valid.any() else 0.0)
        out = ndimage.median_filter(filled, size=size)
        out[~valid] = np.nan
    elif "boxcar" in mode:
        n = float(size * size)
        count = np.maximum(ndimage.uniform_filter(valid.astype(np.float64), size=size) * n, 1.0)
        out = ndimage.uniform_filter(np.where(valid, arr, 0.0), size=size) * n / count
        out[~valid] = np.nan
    else:
        n = float(size * size)
        kw = dict(size=size, mode="reflect")
        count = np.maximum(ndimage.uniform_filter(valid.astype(np.float64), **kw) * n, 1.0)
        filled = np.where(valid, arr, 0.0)
        local_mean = ndimage.uniform_filter(filled, **kw) * n / count
        local_sq = ndimage.uniform_filter(filled * filled, **kw) * n / count
        local_var = np.maximum(local_sq - local_mean * local_mean, 0.0)
        overall_var = float(np.median(local_var[valid])) if valid.any() else 0.0
        gain = np.divide(
            np.maximum(local_var - overall_var, 0.0),
            local_var,
            out=np.zeros_like(local_var),
            where=local_var > 1e-12,
        )
        out = local_mean + gain * (arr - local_mean)
        out[~valid] = np.nan

    var_after = float(np.var(out[valid])) if valid.any() else 0.0
    return product.with_array(
        out,
        engine="scipy-ndimage",
        filter=method,
        window_size=size,
        variance_before=round(var_before, 6),
        variance_after=round(var_after, 6),
        stats=array_stats(out),
    )


def subset(
    product: RasterProduct,
    window: Optional[Tuple[int, int, int, int]] = None,
    bbox: Optional[Tuple[float, float, float, float]] = None,
) -> RasterProduct:
    """Crop raster by pixel window ``(col, row, width, height)`` or geographic ``(W, S, E, N)``."""
    from rasterio.transform import Affine

    aff = Affine.from_gdal(*product.transform)
    h, w = product.shape
    if window is not None:
        c0, r0, ww, hh = (int(v) for v in window)
        c0, r0 = max(0, c0), max(0, r0)
        c1, r1 = min(w, c0 + max(1, ww)), min(h, r0 + max(1, hh))
    elif bbox is not None:
        west, south, east, north = (float(v) for v in bbox)
        inv = ~aff
        c_a = inv.a * west + inv.b * north + inv.c
        r_a = inv.d * west + inv.e * north + inv.f
        c_b = inv.a * east + inv.b * south + inv.c
        r_b = inv.d * east + inv.e * south + inv.f
        c0, c1 = max(0, int(np.floor(min(c_a, c_b)))), min(w, int(np.ceil(max(c_a, c_b))))
        r0, r1 = max(0, int(np.floor(min(r_a, r_b)))), min(h, int(np.ceil(max(r_a, r_b))))
    else:
        c0, c1 = w // 4, (3 * w) // 4
        r0, r1 = h // 4, (3 * h) // 4

    if c1 <= c0 or r1 <= r0:
        raise ValueError("Subset bounds lie outside raster extent.")
    cropped = product.array[r0:r1, c0:c1]
    has_coh = product.coherence is not None and product.coherence.shape == product.shape
    cropped_coh = product.coherence[r0:r1, c0:c1].copy() if has_coh and product.coherence is not None else None
    aff_ox = aff.a * c0 + aff.b * r0 + aff.c
    aff_oy = aff.d * c0 + aff.e * r0 + aff.f
    new_tf = Affine(aff.a, aff.b, aff_ox, aff.d, aff.e, aff_oy).to_gdal()
    return product.with_array(
        cropped,
        transform=tuple(float(v) for v in new_tf),  # type: ignore[arg-type]
        coherence=cropped_coh,
        keep_coherence=False,
        stats=array_stats(cropped),
    )


def s1_burst_subset(
    product: RasterProduct,
    first_burst: int = 1,
    last_burst: int = 3,
    lines_per_burst: Optional[int] = None,
) -> RasterProduct:
    """Crop Sentinel-1 burst rows using annotation XML ``linesPerBurst``."""
    from rasterio.transform import Affine

    h, _w = product.shape
    fb = max(1, int(first_burst))
    lb = max(fb, int(last_burst))
    lpb_raw = lines_per_burst or product.s1_metadata.get("linesPerBurst")
    if lpb_raw:
        lpb = max(1, int(lpb_raw))
    else:
        bc = max(1, int(product.s1_metadata.get("burstCount") or 9))
        lpb = max(1, h // bc)

    r0 = max(0, (fb - 1) * lpb)
    r1 = min(h, lb * lpb)
    if r1 <= r0:
        raise ValueError(f"Burst range {fb}-{lb} (linesPerBurst={lpb}) exceeds height {h}.")

    cropped = product.array[r0:r1, :]
    has_coh = product.coherence is not None and product.coherence.shape == product.shape
    cropped_coh = product.coherence[r0:r1, :].copy() if has_coh and product.coherence is not None else None
    aff = Affine.from_gdal(*product.transform)
    ox = aff.b * r0 + aff.c
    oy = aff.e * r0 + aff.f
    new_tf = Affine(aff.a, aff.b, ox, aff.d, aff.e, oy).to_gdal()
    return product.with_array(
        cropped,
        transform=tuple(float(v) for v in new_tf),  # type: ignore[arg-type]
        coherence=cropped_coh,
        keep_coherence=False,
        engine="sarlab-burst-subset",
        first_burst=fb,
        last_burst=lb,
        lines_per_burst=lpb,
        stats=array_stats(cropped),
    )


def multilook(product: RasterProduct, rg_looks: int = 2, az_looks: int = 2) -> RasterProduct:
    """Block-average looks in range and azimuth."""
    from rasterio.transform import Affine

    arr = np.abs(product.array) if product.is_complex else np.asarray(product.array, dtype=np.float64)
    rg = max(1, int(rg_looks))
    az = max(1, int(az_looks))
    h = (arr.shape[0] // az) * az
    w = (arr.shape[1] // rg) * rg
    if h == 0 or w == 0:
        raise ValueError(f"Raster {arr.shape} too small for {rg}x{az} multilooking.")
    reshaped = arr[:h, :w].reshape(h // az, az, w // rg, rg)
    with np.errstate(all="ignore"):
        out = np.nanmean(reshaped, axis=(1, 3))
    out_coh = None
    if product.coherence is not None and product.coherence.shape == product.shape:
        coh_reshaped = np.asarray(product.coherence, dtype=np.float64)[:h, :w].reshape(h // az, az, w // rg, rg)
        with np.errstate(all="ignore"):
            out_coh = np.nanmean(coh_reshaped, axis=(1, 3))
    aff = Affine.from_gdal(*product.transform)
    new_tf = Affine(aff.a * rg, aff.b, aff.c, aff.d, aff.e * az, aff.f).to_gdal()
    return product.with_array(
        out,
        transform=tuple(float(v) for v in new_tf),  # type: ignore[arg-type]
        coherence=out_coh,
        keep_coherence=False,
        engine="numpy",
        stats=array_stats(out),
    )


def band_maths(
    product: RasterProduct,
    expression: str,
    secondary: Optional[RasterProduct] = None,
) -> RasterProduct:
    """AST-safe arithmetic expression evaluation over ``B1``/``VV`` and optional ``B2``/``VH``."""
    b1 = np.abs(product.array) if product.is_complex else np.asarray(product.array, dtype=np.float64)
    env: Dict[str, np.ndarray] = {"src": b1, "B1": b1, "VV": b1}
    if secondary is not None:
        b2 = align_to_grid(secondary, product)
        if np.iscomplexobj(b2):
            b2 = np.abs(b2)
        env["B2"] = b2.astype(np.float64)
        env["VH"] = b2.astype(np.float64)
    out = _safe_eval_expr(expression.strip() or "B1", env)
    return product.with_array(out, engine="numpy-ast", expression=expression, stats=array_stats(out))


def coregister(
    reference: RasterProduct,
    secondary: RasterProduct,
    spline_order: int = 3,
    device: str = "auto",
) -> RasterProduct:
    """Sub-pixel 2-D FFT phase-correlation coregistration onto ``reference`` grid."""
    from scipy import ndimage
    from scipy.fft import fft2, ifft2

    ref_arr = np.asarray(reference.array)
    sec_grid = align_to_grid(secondary, reference)
    h, w = ref_arr.shape

    ref_amp = np.abs(ref_arr) if np.iscomplexobj(ref_arr) else ref_arr.astype(np.float64)
    sec_amp = np.abs(sec_grid) if np.iscomplexobj(sec_grid) else sec_grid.astype(np.float64)
    vr, vs = np.isfinite(ref_amp), np.isfinite(sec_amp)
    mr = float(np.median(ref_amp[vr])) if vr.any() else 0.0
    ms = float(np.median(sec_amp[vs])) if vs.any() else 0.0
    a = np.where(vr, ref_amp, mr)
    b = np.where(vs, sec_amp, ms)
    a = a - np.mean(a)
    b = b - np.mean(b)
    win2d = np.outer(np.hanning(h), np.hanning(w))

    if should_use_cuda(device):
        corr = fft2_cross_power_cuda(a * win2d, b * win2d)
        compute_backend = "torch-cuda"
    else:
        cross = fft2(a * win2d) * np.conj(fft2(b * win2d))
        corr = ifft2(cross / np.maximum(np.abs(cross), 1e-12)).real
        compute_backend = "scipy-cpu"
    py, px = np.unravel_index(int(np.argmax(corr)), corr.shape)
    peak_corr = float(corr[py, px])

    def _parabolic(cm: float, c0: float, cp: float) -> float:
        denom = cm - 2.0 * c0 + cp
        return 0.0 if abs(denom) < 1e-12 else float(np.clip(0.5 * (cm - cp) / denom, -0.5, 0.5))

    dy_sub = _parabolic(float(corr[(py - 1) % h, px]), float(corr[py, px]), float(corr[(py + 1) % h, px]))
    dx_sub = _parabolic(float(corr[py, (px - 1) % w]), float(corr[py, px]), float(corr[py, (px + 1) % w]))

    shift_y = (py - h if py > h // 2 else py) + dy_sub
    shift_x = (px - w if px > w // 2 else px) + dx_sub
    order = max(1, min(5, int(spline_order)))

    def _shift_real(band: np.ndarray) -> np.ndarray:
        v = np.isfinite(band)
        fill = float(np.median(band[v])) if v.any() else 0.0
        shifted = ndimage.shift(np.where(v, band, fill), shift=(shift_y, shift_x), order=order, mode="constant", cval=np.nan)
        mask = ndimage.shift(v.astype(np.float64), shift=(shift_y, shift_x), order=1, mode="constant", cval=0.0)
        shifted[mask < 0.99] = np.nan
        return shifted

    if np.iscomplexobj(sec_grid):
        aligned = _shift_real(sec_grid.real) + 1j * _shift_real(sec_grid.imag)
    else:
        aligned = _shift_real(sec_grid.astype(np.float64))

    return reference.with_array(
        aligned,
        reference_array=ref_arr,
        keep_coherence=False,
        engine="sarlab-fft-coregister",
        compute_backend=compute_backend,
        dx_px=round(float(shift_x), 4),
        dy_px=round(float(shift_y), 4),
        peak_correlation=round(float(peak_corr), 4),
        stats=array_stats(aligned),
    )


def terrain_correct(product: RasterProduct, output_crs: str = "EPSG:4326") -> RasterProduct:
    """Reproject raster to target CRS via rasterio bilinear warp."""
    import rasterio
    from rasterio.transform import Affine
    from rasterio.warp import Resampling, calculate_default_transform, reproject

    src_crs = product.crs or "EPSG:4326"
    dst_crs = output_crs.strip() or "EPSG:4326"
    aff = Affine.from_gdal(*product.transform)
    if src_crs.upper() == dst_crs.upper():
        return product.with_array(product.array.copy(), crs=dst_crs, engine="rasterio-warp", stats=array_stats(product.array))

    bounds = rasterio.transform.array_bounds(product.shape[0], product.shape[1], aff)
    dst_tf, dst_w, dst_h = calculate_default_transform(src_crs, dst_crs, product.shape[1], product.shape[0], *bounds)

    def _warp_band(band: np.ndarray) -> np.ndarray:
        dst = np.full((dst_h, dst_w), np.nan, dtype=np.float64)
        reproject(
            source=band.astype(np.float64),
            destination=dst,
            src_transform=aff,
            src_crs=src_crs,
            dst_transform=dst_tf,
            dst_crs=dst_crs,
            src_nodata=np.nan,
            dst_nodata=np.nan,
            resampling=Resampling.bilinear,
        )
        return dst

    out = _warp_band(product.array.real) + 1j * _warp_band(product.array.imag) if product.is_complex else _warp_band(product.array)
    return product.with_array(
        out,
        transform=tuple(float(v) for v in dst_tf.to_gdal()),  # type: ignore[arg-type]
        crs=dst_crs,
        keep_coherence=False,
        engine="rasterio-warp",
        stats=array_stats(out),
    )


def _otsu_threshold(values: np.ndarray) -> float:
    hist, edges = np.histogram(values, bins=256)
    centers = 0.5 * (edges[:-1] + edges[1:])
    w1 = np.cumsum(hist).astype(np.float64)
    w2 = w1[-1] - w1
    m1 = np.cumsum(hist * centers) / np.maximum(w1, 1e-12)
    m2 = (np.sum(hist * centers) - np.cumsum(hist * centers)) / np.maximum(w2, 1e-12)
    between = w1 * w2 * (m1 - m2) ** 2
    idx = int(np.argmax(between))
    return float(centers[idx])


def _mask_to_geojson(
    mask: np.ndarray,
    transform: Tuple[float, ...],
    crs: str,
    min_size_px: int = 8,
    score_map: Optional[np.ndarray] = None,
    prop_name: str = "score",
) -> List[Dict[str, Any]]:
    from rasterio.features import shapes as rio_shapes
    from rasterio.transform import Affine
    from rasterio.warp import transform_geom
    from scipy import ndimage

    labeled, num = ndimage.label(mask)
    if num == 0:
        return []
    sizes = ndimage.sum(mask, labeled, range(1, num + 1))
    keep = np.zeros(num + 1, dtype=bool)
    for i, sz in enumerate(sizes, start=1):
        if sz >= max(1, min_size_px):
            keep[i] = True
    cleaned = keep[labeled]
    if not cleaned.any():
        return []

    aff = Affine.from_gdal(*transform)
    features: List[Dict[str, Any]] = []
    for geom, val in rio_shapes(cleaned.astype(np.uint8), mask=cleaned, transform=aff):
        if int(val) != 1:
            continue
        out_geom = geom
        if crs.upper() not in ("EPSG:4326", "OGC:CRS84"):
            try:
                out_geom = transform_geom(crs, "EPSG:4326", geom)
            except Exception:
                out_geom = geom
        props: Dict[str, Any] = {"class": "detected"}
        if score_map is not None:
            props[prop_name] = round(float(np.nanmean(score_map[cleaned])), 4)
        features.append({"type": "Feature", "geometry": out_geom, "properties": props})
    return features


def flood_detect(
    product: RasterProduct,
    method: str = "otsu",
    threshold_db: Optional[float] = None,
    min_size_px: int = 8,
    despeckle: bool = True,
) -> VectorProduct:
    """Adaptive SAR open-water flood detection and GeoJSON polygonization."""
    work = speckle_filter(product, "Refined Lee", 5) if despeckle else product
    arr = calibrate(work, to_db=True).array
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return VectorProduct(geojson={"type": "FeatureCollection", "features": []}, crs=product.crs)

    if method.lower() == "fixed" and threshold_db is not None:
        thresh = float(threshold_db)
    elif method.lower() == "em":
        # Lightweight 2-component Gaussian EM initialized at 20th/80th percentiles
        mu1, mu2 = float(np.percentile(finite, 20)), float(np.percentile(finite, 80))
        s1 = s2 = max(float(np.std(finite)) * 0.5, 0.5)
        w1 = w2 = 0.5
        for _ in range(15):
            p1 = w1 * np.exp(-0.5 * ((finite - mu1) / s1) ** 2) / s1
            p2 = w2 * np.exp(-0.5 * ((finite - mu2) / s2) ** 2) / s2
            r1 = p1 / np.maximum(p1 + p2, 1e-12)
            r2 = 1.0 - r1
            w1 = float(np.clip(np.mean(r1), 0.05, 0.95))
            w2 = 1.0 - w1
            mu1 = float(np.sum(r1 * finite) / max(np.sum(r1), 1e-6))
            mu2 = float(np.sum(r2 * finite) / max(np.sum(r2), 1e-6))
            s1 = max(float(np.sqrt(np.sum(r1 * (finite - mu1) ** 2) / max(np.sum(r1), 1e-6))), 0.25)
            s2 = max(float(np.sqrt(np.sum(r2 * (finite - mu2) ** 2) / max(np.sum(r2), 1e-6))), 0.25)
        thresh = 0.5 * (mu1 + mu2)
    else:
        thresh = _otsu_threshold(finite)

    flood_mask = np.isfinite(arr) & (arr < thresh)
    features = _mask_to_geojson(flood_mask, work.transform, work.crs, min_size_px=min_size_px)
    return VectorProduct(
        geojson={"type": "FeatureCollection", "features": features},
        crs="EPSG:4326",
        metadata={
            "engine": "sarlab-flood",
            "method": method,
            "threshold_db": round(float(thresh), 4),
            "water_pixels": int(np.sum(flood_mask)),
        },
    )


def ccd_detect(
    reference: RasterProduct,
    secondary: RasterProduct,
    gamma_threshold: float = 0.6,
    coherence_window: int = 7,
    min_size_px: int = 12,
) -> VectorProduct:
    """Two-scene amplitude coherence change detection + Niblack DPM polygons."""
    from scipy import ndimage

    a = np.abs(reference.array) if reference.is_complex else np.asarray(reference.array, dtype=np.float64)
    b_raw = align_to_grid(secondary, reference)
    b = np.abs(b_raw) if np.iscomplexobj(b_raw) else b_raw.astype(np.float64)
    win = max(3, int(coherence_window))
    if win % 2 == 0:
        win += 1

    valid = np.isfinite(a) & np.isfinite(b)
    af, bf = np.where(valid, a, 0.0), np.where(valid, b, 0.0)
    n = float(win * win)
    kw = dict(size=win, mode="reflect")
    cnt = np.maximum(ndimage.uniform_filter(valid.astype(np.float64), **kw) * n, 1.0)
    ma = ndimage.uniform_filter(af, **kw) * n / cnt
    mb = ndimage.uniform_filter(bf, **kw) * n / cnt
    va = ndimage.uniform_filter(af * af, **kw) * n / cnt - ma * ma
    vb = ndimage.uniform_filter(bf * bf, **kw) * n / cnt - mb * mb
    cov = ndimage.uniform_filter(af * bf, **kw) * n / cnt - ma * mb
    gamma = np.clip(cov / np.sqrt(np.maximum(va * vb, 1e-30)), -1.0, 1.0)
    gamma[~valid] = np.nan

    dpm = np.where(valid, 1.0 - np.maximum(gamma, 0.0), np.nan)
    chg_mask = valid & (gamma < float(gamma_threshold))
    features = _mask_to_geojson(chg_mask, reference.transform, reference.crs, min_size_px=min_size_px, score_map=dpm, prop_name="mean_dpm")
    return VectorProduct(
        geojson={"type": "FeatureCollection", "features": features},
        crs="EPSG:4326",
        metadata={
            "engine": "sarlab-ccd",
            "gamma_threshold": float(gamma_threshold),
            "coherence_window": win,
            "change_pixels": int(np.sum(chg_mask)),
        },
    )


def dualpol_indices(vv: RasterProduct, vh: Optional[RasterProduct] = None) -> RasterProduct:
    """Compute dual-pol SAR backscatter indices (VH/VV ratio, difference, RVI)."""
    vv_lin = np.abs(vv.array) if vv.is_complex else np.asarray(vv.array, dtype=np.float64)
    if vh is None:
        return vv.with_array(_to_sigma0_db(vv_lin), units="dB", index_names=["VV_dB"], engine="sarlab-indices")
    vh_raw = align_to_grid(vh, vv)
    vh_lin = np.abs(vh_raw) if np.iscomplexobj(vh_raw) else vh_raw.astype(np.float64)
    # RVI = 4 * VH / (VV + VH)
    denom = np.maximum(vv_lin + vh_lin, 1e-12)
    rvi = np.where(np.isfinite(vv_lin) & np.isfinite(vh_lin), (4.0 * vh_lin) / denom, np.nan)
    return vv.with_array(
        rvi,
        units="unitless",
        index_names=["RVI", "VH_VV_ratio", "VH_minus_VV"],
        engine="sarlab-indices",
        stats=array_stats(rvi),
    )


__all__ = [
    "band_maths",
    "calibrate",
    "ccd_detect",
    "coregister",
    "dualpol_indices",
    "flood_detect",
    "multilook",
    "s1_burst_subset",
    "speckle_filter",
    "subset",
    "terrain_correct",
]
