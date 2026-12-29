"""Raster, HDF5 MintPy, and Sentinel-1 .SAFE/.zip I/O with grid alignment."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np

from .types import (
    NISAR_LBAND_WAVELENGTH_M,
    SPEED_OF_LIGHT_M_S,
    RasterProduct,
    VectorProduct,
    array_stats,
    bounds_from_gdal_transform,
)


def parse_s1_annotation_xml(xml_bytes: bytes) -> Dict[str, Any]:
    """Extract radar wavelength, incidence angle, pass direction, and burst geometry."""
    import xml.etree.ElementTree as ET

    meta: Dict[str, Any] = {}
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError:
        return meta

    def _find_text(tag_name: str) -> Optional[str]:
        for elem in root.iter():
            if elem.tag.split("}")[-1] == tag_name and elem.text and elem.text.strip():
                return elem.text.strip()
        return None

    freq_txt = _find_text("radarFrequency")
    if freq_txt:
        try:
            freq_hz = float(freq_txt)
            if freq_hz > 0:
                meta["radarFrequencyHz"] = freq_hz
                meta["wavelength_m"] = SPEED_OF_LIGHT_M_S / freq_hz
        except ValueError:
            pass

    inc_txt = _find_text("incidenceAngleMidSwath")
    if inc_txt:
        try:
            meta["incidenceAngleMidSwath"] = float(inc_txt)
        except ValueError:
            pass

    pass_txt = _find_text("pass")
    if pass_txt:
        meta["pass"] = pass_txt.upper()

    for key in ("linesPerBurst", "samplesPerBurst"):
        val_txt = _find_text(key)
        if val_txt:
            try:
                meta[key] = int(val_txt)
            except ValueError:
                pass

    burst_count = sum(1 for elem in root.iter() if elem.tag.split("}")[-1] == "burst")
    if burst_count:
        meta["burstCount"] = burst_count

    orbit_count = sum(1 for elem in root.iter() if elem.tag.split("}")[-1] == "orbit")
    if orbit_count:
        meta["orbitStateVectorCount"] = orbit_count

    return meta


def _read_rasterio(
    href: str,
    is_remote: bool = False,
    *,
    bounds: Optional[Tuple[float, float, float, float]] = None,
    zero_is_nodata: bool = False,
) -> RasterProduct:
    import rasterio
    from rasterio.windows import Window, from_bounds

    target_href = (
        f"/vsicurl/{href}"
        if is_remote and bounds is not None and href.startswith(("http://", "https://"))
        else href
    )
    with rasterio.open(target_href) as src:
        if bounds is not None:
            west, south, east, north = bounds
            win = from_bounds(west, south, east, north, transform=src.transform).round_offsets().round_lengths()
            col_off = max(0, min(src.width, int(win.col_off)))
            row_off = max(0, min(src.height, int(win.row_off)))
            width = max(0, min(src.width - col_off, int(win.width)))
            height = max(0, min(src.height - row_off, int(win.height)))
            if width <= 0 or height <= 0:
                raise ValueError(f"Requested bounds {bounds} do not intersect raster '{href}'.")
            clipped_win = Window(col_off, row_off, width, height)
            raw = src.read(1, window=clipped_win)
            tf = tuple(float(x) for x in src.window_transform(clipped_win).to_gdal())
        else:
            raw = src.read(1)
            tf = tuple(float(x) for x in src.transform.to_gdal())

        is_complex = np.iscomplexobj(raw)
        if is_complex:
            arr = raw.astype(np.complex128)
        else:
            arr = raw.astype(np.float64)
            if src.nodata is not None:
                arr = np.where(arr == src.nodata, np.nan, arr)
            if zero_is_nodata:
                arr = np.where(arr == 0.0, np.nan, arr)
        crs = src.crs.to_string() if src.crs else "EPSG:4326"
        return RasterProduct(
            array=arr,
            transform=(tf[0], tf[1], tf[2], tf[3], tf[4], tf[5]),
            crs=crs,
            units="complex_slc" if is_complex else "raw",
            metadata={
                "engine": "rasterio",
                "is_remote": is_remote,
                "dtype": "complex64" if is_complex else str(raw.dtype),
                "stats": array_stats(arr),
            },
            product_path=href,
        )


def _read_hdf5(path: Path) -> RasterProduct:
    import h5py

    with h5py.File(path, "r") as hf:
        ds_name = None
        for candidate in ("velocity", "temporalCoherence", "coherence", "displacement", "data"):
            if candidate in hf and isinstance(hf[candidate], h5py.Dataset) and hf[candidate].ndim == 2:
                ds_name = candidate
                break
        if ds_name is None:
            for key in hf.keys():
                obj = hf[key]
                if isinstance(obj, h5py.Dataset) and obj.ndim == 2 and np.issubdtype(obj.dtype, np.number):
                    ds_name = key
                    break
        if ds_name is None:
            raise ValueError(f"No 2-D numeric dataset found in HDF5 file: {path.name}")

        ds = hf[ds_name]
        arr = np.asarray(ds[()], dtype=np.float64)
        attrs = dict(hf.attrs)
        attrs.update(dict(ds.attrs))

        def _attr_float(name: str, default: float) -> float:
            val = attrs.get(name)
            if val is None:
                return default
            if isinstance(val, (bytes, np.bytes_)):
                val = val.decode("utf-8", errors="ignore")
            return float(val)

        raw_unit = attrs.get("UNIT")
        unit_str = (
            raw_unit.decode("utf-8", errors="ignore")
            if isinstance(raw_unit, (bytes, np.bytes_))
            else (str(raw_unit) if raw_unit is not None else "")
        ).strip()

        tf = (
            _attr_float("X_FIRST", 0.0),
            _attr_float("X_STEP", 0.0005),
            0.0,
            _attr_float("Y_FIRST", 0.0),
            0.0,
            _attr_float("Y_STEP", -0.0005),
        )
        coh_arr: Optional[np.ndarray] = None
        coherence_source: Optional[str] = None
        if ds_name in ("velocity", "displacement"):
            for cand_name in ("temporalCoherence.h5", "coherence.h5"):
                coh_path = path.parent / cand_name
                if not coh_path.is_file() or coh_path.resolve() == path.resolve():
                    continue
                try:
                    with h5py.File(coh_path, "r") as chf:
                        for cds_name in ("temporalCoherence", "coherence"):
                            if (
                                cds_name in chf
                                and isinstance(chf[cds_name], h5py.Dataset)
                                and chf[cds_name].ndim == 2
                                and np.issubdtype(chf[cds_name].dtype, np.number)
                                and tuple(chf[cds_name].shape) == tuple(arr.shape)
                            ):
                                raw_coh = np.asarray(chf[cds_name][()], dtype=np.float64)
                                fin_coh = np.isfinite(raw_coh)
                                clipped = np.full_like(raw_coh, np.nan)
                                clipped[fin_coh] = np.clip(raw_coh[fin_coh], 0.0, 1.0)
                                coh_arr = clipped
                                coherence_source = str(coh_path)
                                break
                    if coh_arr is not None:
                        break
                except Exception:
                    continue

        meta: Dict[str, Any] = {
            "engine": "h5py",
            "dataset": ds_name,
            "unit_attr": unit_str,
            "stats": array_stats(arr),
        }
        if coherence_source is not None:
            meta["coherence_source"] = coherence_source

        return RasterProduct(
            array=arr,
            transform=tf,
            crs="EPSG:4326",
            units=unit_str or ("m/yr" if ds_name == "velocity" else "unitless"),
            coherence=coh_arr,
            metadata=meta,
            product_path=str(path),
        )


def _read_s1_zip(path: Path, polarization: str = "VV", subswath: str = "IW2") -> RasterProduct:
    pol = polarization.lower()
    sw = subswath.lower()
    with zipfile.ZipFile(path, "r") as zf:
        names = zf.namelist()
        tiffs = [
            n for n in names
            if "measurement/" in n.lower() and n.lower().endswith((".tiff", ".tif"))
        ]
        ann_xmls = [
            n for n in names
            if "annotation/" in n.lower() and "calibration/" not in n.lower() and n.lower().endswith(".xml")
        ]
        s1_meta: Dict[str, Any] = {}
        if ann_xmls:
            chosen_ann = next(
                (n for n in ann_xmls if pol in n.lower() and sw in n.lower()),
                next((n for n in ann_xmls if pol in n.lower()), ann_xmls[0]),
            )
            s1_meta = parse_s1_annotation_xml(zf.read(chosen_ann))

    if not tiffs:
        raise ValueError(f"Sentinel-1 archive '{path.name}' contains no measurement GeoTIFF.")
    chosen = next(
        (n for n in tiffs if pol in n.lower() and sw in n.lower()),
        next((n for n in tiffs if pol in n.lower()), tiffs[0]),
    )
    prod = _read_rasterio(f"/vsizip/{path}/{chosen}", is_remote=False)
    prod.product_path = str(path)
    prod.s1_metadata = s1_meta
    prod.metadata["measurement"] = chosen
    return prod


def _read_s1_safe(path: Path, polarization: str = "VV", subswath: str = "IW2") -> RasterProduct:
    pol = polarization.lower()
    sw = subswath.lower()
    meas = path / "measurement"
    tiffs = sorted(meas.glob("*.tif*")) if meas.is_dir() else []
    if not tiffs:
        raise ValueError(f"No measurement GeoTIFFs found inside SAFE product: {path.name}")
    chosen = next(
        (p for p in tiffs if pol in p.name.lower() and sw in p.name.lower()),
        next((p for p in tiffs if pol in p.name.lower()), tiffs[0]),
    )
    s1_meta: Dict[str, Any] = {}
    ann_dir = path / "annotation"
    ann_xmls = sorted(ann_dir.glob("*.xml")) if ann_dir.is_dir() else []
    if ann_xmls:
        chosen_ann = next(
            (p for p in ann_xmls if pol in p.name.lower() and sw in p.name.lower()),
            next((p for p in ann_xmls if pol in p.name.lower()), ann_xmls[0]),
        )
        s1_meta = parse_s1_annotation_xml(chosen_ann.read_bytes())

    prod = _read_rasterio(str(chosen), is_remote=False)
    prod.product_path = str(path)
    prod.s1_metadata = s1_meta
    return prod


def _grid_from_xy_coords(
    x: np.ndarray, y: np.ndarray
) -> Tuple[Tuple[float, float, float, float, float, float], bool]:
    """Build a north-up GDAL 6-tuple transform from 1-D x/y coordinate arrays.

    Returns ``(transform, flip_y)`` where ``flip_y=True`` indicates rows should
    be reversed with ``arr[::-1, :]`` so row 0 is the northern edge.
    """
    xv = np.asarray(x, dtype=np.float64).ravel()
    yv = np.asarray(y, dtype=np.float64).ravel()
    dx = float(np.median(np.diff(xv))) if xv.size > 1 else 1.0
    dy_raw = float(np.median(np.diff(yv))) if yv.size > 1 else -1.0
    flip_y = bool(dy_raw > 0)
    dy_abs = abs(dy_raw) if abs(dy_raw) > 0 else 1.0
    dx_abs = abs(dx) if abs(dx) > 0 else 1.0
    x_first = float(xv[0] - 0.5 * dx_abs)
    y_max = float(np.max(yv))
    y_first = y_max + 0.5 * dy_abs
    return (x_first, dx_abs, 0.0, y_first, 0.0, -dy_abs), flip_y


def _crop_array_by_bounds(
    arr: np.ndarray,
    transform: Tuple[float, float, float, float, float, float],
    bounds: Optional[Tuple[float, float, float, float]],
    *,
    coh: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray], Tuple[float, float, float, float, float, float]]:
    if bounds is None:
        return arr, coh, transform
    from rasterio.transform import Affine
    from rasterio.windows import Window, from_bounds

    aff = Affine.from_gdal(*transform)
    h, w = arr.shape[:2]
    win = from_bounds(*bounds, transform=aff).round_offsets().round_lengths()
    c0 = max(0, min(w, int(win.col_off)))
    r0 = max(0, min(h, int(win.row_off)))
    cw = max(0, min(w - c0, int(win.width)))
    rh = max(0, min(h - r0, int(win.height)))
    if cw <= 0 or rh <= 0:
        raise ValueError(f"Requested bounds {bounds} do not intersect product extent.")
    clipped = Window(c0, r0, cw, rh)
    new_tf = (
        float(aff.a),
        float(aff.b),
        float(aff.a * c0 + aff.b * r0 + aff.c),
        float(aff.d),
        float(aff.e),
        float(aff.d * c0 + aff.e * r0 + aff.f),
    )
    arr_c = arr[r0 : r0 + rh, c0 : c0 + cw]
    coh_c = coh[r0 : r0 + rh, c0 : c0 + cw] if coh is not None else None
    return arr_c, coh_c, new_tf


def _decode_crs_dataset(obj: Any, default: str = "EPSG:4326") -> str:
    if obj is None:
        return default
    try:
        if hasattr(obj, "attrs"):
            for attr_key in ("epsg_code", "EPSG_code", "epsg"):
                if attr_key in obj.attrs:
                    return f"EPSG:{int(obj.attrs[attr_key])}"
            for attr_key in ("crs_wkt", "spatial_ref"):
                if attr_key in obj.attrs:
                    val = obj.attrs[attr_key]
                    if isinstance(val, (bytes, np.bytes_)):
                        val = val.decode("utf-8", errors="ignore")
                    text = str(val).strip()
                    if text:
                        return text
        if hasattr(obj, "ndim") and obj.ndim == 0:
            raw = obj[()]
            if isinstance(raw, (bytes, np.bytes_)):
                raw = raw.decode("utf-8", errors="ignore")
            if isinstance(raw, (int, np.integer)):
                return f"EPSG:{int(raw)}"
            text = str(raw).strip()
            if text.isdigit():
                return f"EPSG:{int(text)}"
            if text:
                return text
    except Exception:
        return default
    return default


def _open_h5(source: Union[str, Path, Any]) -> Tuple[Any, Optional[str]]:
    import h5py

    if isinstance(source, (str, Path)):
        p = Path(source).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"HDF5/NetCDF-4 file not found: {p}")
        return h5py.File(p, "r"), str(p)
    return h5py.File(source, "r"), None


def _compute_hdf5_window(
    x: Optional[np.ndarray],
    y: Optional[np.ndarray],
    full_shape: Tuple[int, int],
    *,
    bounds: Optional[Tuple[float, float, float, float]] = None,
    window: Optional[Tuple[int, int, int, int]] = None,
) -> Tuple[slice, slice, Tuple[float, float, float, float, float, float], bool]:
    """Compute lazy HDF5 (row_slice, col_slice, cropped_gdal_transform, flip_y)."""
    from rasterio.transform import Affine
    from rasterio.windows import from_bounds

    full_h, full_w = int(full_shape[0]), int(full_shape[1])
    if x is not None and y is not None:
        tf, flip_y = _grid_from_xy_coords(x, y)
    else:
        tf, flip_y = (0.0, 1.0, 0.0, 0.0, 0.0, -1.0), False

    if window is not None:
        col_off, row_off, w_req, h_req = (int(v) for v in window)
        c0 = max(0, min(full_w, col_off))
        r0 = max(0, min(full_h, row_off))
        cw = max(0, min(full_w - c0, w_req))
        rh = max(0, min(full_h - r0, h_req))
        if cw <= 0 or rh <= 0:
            raise ValueError(f"Requested window {window} does not intersect shape {(full_h, full_w)}.")
    elif bounds is not None:
        aff = Affine.from_gdal(*tf)
        win = from_bounds(*bounds, transform=aff).round_offsets().round_lengths()
        c0 = max(0, min(full_w, int(win.col_off)))
        r0 = max(0, min(full_h, int(win.row_off)))
        cw = max(0, min(full_w - c0, int(win.width)))
        rh = max(0, min(full_h - r0, int(win.height)))
        if cw <= 0 or rh <= 0:
            raise ValueError(f"Requested bounds {bounds} do not intersect product extent.")
    else:
        return slice(0, full_h), slice(0, full_w), tf, flip_y

    aff = Affine.from_gdal(*tf)
    new_tf_aff = Affine(
        aff.a,
        aff.b,
        aff.a * c0 + aff.b * r0 + aff.c,
        aff.d,
        aff.e,
        aff.d * c0 + aff.e * r0 + aff.f,
    )
    new_tf_raw = tuple(float(v) for v in new_tf_aff.to_gdal())
    new_tf = (new_tf_raw[0], new_tf_raw[1], new_tf_raw[2], new_tf_raw[3], new_tf_raw[4], new_tf_raw[5])
    if flip_y:
        nr0 = full_h - (r0 + rh)
        nr1 = full_h - r0
        return slice(nr0, nr1), slice(c0, c0 + cw), new_tf, True
    return slice(r0, r0 + rh), slice(c0, c0 + cw), new_tf, False


def _apply_fill_value(arr: np.ndarray, ds: Any) -> np.ndarray:
    if np.iscomplexobj(arr):
        out = arr.astype(np.complex128, copy=False)
        bad = ~np.isfinite(out.real) | ~np.isfinite(out.imag)
        if np.any(bad):
            out = out.copy()
            out[bad] = np.nan + 1j * np.nan
        return out
    out = arr.astype(np.float64, copy=False)
    fill = ds.attrs.get("_FillValue")
    if fill is not None:
        try:
            fv = float(fill[0] if np.ndim(fill) > 0 else fill)
            if np.isfinite(fv):
                out = np.where(out == fv, np.nan, out)
        except (TypeError, ValueError):
            pass
    return out


def _nisar_band_root(hf: Any, product: str) -> Tuple[str, str]:
    for band in ("LSAR", "SSAR"):
        root = f"/science/{band}/{product}"
        if root in hf:
            return band, root
    raise KeyError(f"Neither /science/LSAR/{product} nor /science/SSAR/{product} found in HDF5 file.")


def _nisar_wavelength_m(hf: Any, freq_base: str, band: str, product: str = "", freq_grp: str = "") -> float:
    cands = [
        f"{freq_base}/centerFrequency",
        f"{freq_base}/unwrappedInterferogram/centerFrequency",
        f"{freq_base}/wrappedInterferogram/centerFrequency",
    ]
    if product and freq_grp:
        cands.append(f"/science/{band}/{product}/metadata/sourceData/swaths/{freq_grp}/centerFrequency")
    for cand in cands:
        obj = hf.get(cand)
        if obj is not None:
            try:
                freq_hz = float(np.asarray(obj[()]).ravel()[0])
                if np.isfinite(freq_hz) and freq_hz > 0:
                    return SPEED_OF_LIGHT_M_S / freq_hz
            except Exception:
                continue
    return NISAR_LBAND_WAVELENGTH_M if band == "LSAR" else 0.0937


def read_nisar_gunw(
    path: Union[str, Path, Any],
    *,
    frequency: str = "A",
    polarization: Optional[str] = None,
    layer: str = "unwrapped",
    apply_ionosphere: bool = False,
    bounds: Optional[Tuple[float, float, float, float]] = None,
    window: Optional[Tuple[int, int, int, int]] = None,
) -> RasterProduct:
    """Read an official NASA NISAR Level-2 GUNW HDF5 interferogram product (LSAR/SSAR, lazy-sliced)."""
    from scipy import ndimage

    freq_grp = f"frequency{frequency.strip().upper()}"
    layer_key = layer.strip().lower()
    ifg_group_name = "wrappedInterferogram" if layer_key == "wrapped" else "unwrappedInterferogram"
    ds_name = "wrappedInterferogram" if layer_key == "wrapped" else "unwrappedPhase"

    hf, path_str = _open_h5(path)
    label = path_str or "<stream>"
    with hf:
        band, root = _nisar_band_root(hf, "GUNW")
        base = f"{root}/grids/{freq_grp}"
        ifg_grp_path = f"{base}/{ifg_group_name}"
        if ifg_grp_path not in hf:
            raise KeyError(f"Group '{ifg_grp_path}' not found in NISAR GUNW file: {label}")
        ifg_grp = hf[ifg_grp_path]

        if polarization is not None:
            pol = polarization.strip().upper()
        else:
            pol = next(
                (cand for cand in ("HH", "VV", "HV", "VH") if cand in ifg_grp),
                None,
            )
            if pol is None:
                raise KeyError(f"No supported polarization group found under '{ifg_grp_path}'.")

        ds_path = f"{ifg_grp_path}/{pol}/{ds_name}"
        coh_path = f"{ifg_grp_path}/{pol}/coherenceMagnitude"
        if ds_path not in hf:
            raise KeyError(f"Dataset '{ds_path}' not found in NISAR GUNW file: {label}")

        ds = hf[ds_path]
        full_shape = (int(ds.shape[0]), int(ds.shape[1]))
        x_ds = hf.get(f"{ifg_grp_path}/xCoordinates") or hf.get(f"{base}/xCoordinates")
        y_ds = hf.get(f"{ifg_grp_path}/yCoordinates") or hf.get(f"{base}/yCoordinates")
        x_vals = np.asarray(x_ds[()], dtype=np.float64) if x_ds is not None else None
        y_vals = np.asarray(y_ds[()], dtype=np.float64) if y_ds is not None else None
        r_sl, c_sl, tf, flip_y = _compute_hdf5_window(x_vals, y_vals, full_shape, bounds=bounds, window=window)

        raw = np.asarray(ds[r_sl, c_sl])
        if np.iscomplexobj(raw):
            bad = ~np.isfinite(raw.real) | ~np.isfinite(raw.imag)
            arr = np.angle(raw).astype(np.float64)
            arr[bad] = np.nan
        else:
            arr = _apply_fill_value(raw, ds)

        # Apply NASA validDataMask when present
        vmask_path = f"{ifg_grp_path}/{pol}/validDataMask"
        if vmask_path in hf and tuple(hf[vmask_path].shape) == full_shape:
            vmask = np.asarray(hf[vmask_path][r_sl, c_sl])
            arr = np.where(vmask == 0, np.nan, arr)

        ionosphere_corrected = False
        if apply_ionosphere and layer_key != "wrapped":
            iono_path = f"{ifg_grp_path}/{pol}/ionospherePhaseScreen"
            if iono_path in hf:
                ids = hf[iono_path]
                if tuple(ids.shape) == full_shape:
                    iono = _apply_fill_value(np.asarray(ids[r_sl, c_sl]), ids)
                else:
                    iono_full = _apply_fill_value(np.asarray(ids[()]), ids)
                    zf = (full_shape[0] / iono_full.shape[0], full_shape[1] / iono_full.shape[1])
                    num = ndimage.zoom(np.nan_to_num(iono_full, nan=0.0), zf, order=1)
                    den = ndimage.zoom(np.isfinite(iono_full).astype(np.float64), zf, order=1)
                    iono_up = np.where(den > 0.5, num / np.maximum(den, 1e-12), np.nan)
                    iono = iono_up[r_sl, c_sl]
                arr = arr - iono
                ionosphere_corrected = True

        coh_arr: Optional[np.ndarray] = None
        if coh_path in hf and tuple(hf[coh_path].shape) == full_shape:
            cds = hf[coh_path]
            coh_raw = _apply_fill_value(np.asarray(cds[r_sl, c_sl]), cds)
            coh_arr = np.clip(coh_raw, 0.0, 1.0)

        if flip_y:
            arr = arr[::-1, :]
            if coh_arr is not None:
                coh_arr = coh_arr[::-1, :]

        wl_m = _nisar_wavelength_m(hf, base, band, product="GUNW", freq_grp=freq_grp)
        proj_obj = hf.get(f"{ifg_grp_path}/projection") or hf.get(f"{base}/projection")
        crs = _decode_crs_dataset(proj_obj, default="EPSG:4326")

    if coh_arr is not None:
        coh_arr[~np.isfinite(arr)] = np.nan
    meta: Dict[str, Any] = {
        "engine": "h5py-nisar-gunw",
        "mission": "NISAR",
        "product_type": "GUNW",
        "band": band,
        "frequency": freq_grp,
        "polarization": pol,
        "layer": layer_key,
        "full_shape": list(full_shape),
        "coherence_source": "nisar_gunw" if coh_arr is not None else None,
        "stats": array_stats(arr),
    }
    if apply_ionosphere:
        meta["ionosphere_corrected"] = ionosphere_corrected
    return RasterProduct(
        array=arr,
        transform=tf,
        crs=crs,
        units="rad",
        coherence=coh_arr,
        s1_metadata={"wavelength_m": wl_m, "mission": "NISAR", "band": band},
        metadata=meta,
        product_path=path_str,
    )


def read_nisar_gcov(
    path: Union[str, Path, Any],
    *,
    frequency: str = "A",
    term: Optional[str] = None,
    bounds: Optional[Tuple[float, float, float, float]] = None,
    window: Optional[Tuple[int, int, int, int]] = None,
) -> RasterProduct:
    """Read an official NASA NISAR Level-2 GCOV RTC backscatter covariance HDF5 product (LSAR/SSAR, lazy-sliced)."""
    freq_grp = f"frequency{frequency.strip().upper()}"
    hf, path_str = _open_h5(path)
    label = path_str or "<stream>"
    with hf:
        band, root = _nisar_band_root(hf, "GCOV")
        base = f"{root}/grids/{freq_grp}"
        if base not in hf:
            raise KeyError(f"Group '{base}' not found in NISAR GCOV file: {label}")
        fgrp = hf[base]

        if term is not None:
            chosen_term = term.strip().upper()
        else:
            chosen_term = next(
                (cand for cand in ("HHHH", "VVVV", "HVHV", "VHVH") if cand in fgrp),
                None,
            )
            if chosen_term is None:
                raise KeyError(f"No diagonal covariance term (HHHH/VVVV/HVHV/VHVH) found under '{base}'.")
        if chosen_term not in fgrp:
            raise KeyError(f"Covariance term '{chosen_term}' not found under '{base}'.")

        ds = fgrp[chosen_term]
        full_shape = (int(ds.shape[0]), int(ds.shape[1]))
        x_ds = fgrp.get("xCoordinates")
        y_ds = fgrp.get("yCoordinates")
        x_vals = np.asarray(x_ds[()], dtype=np.float64) if x_ds is not None else None
        y_vals = np.asarray(y_ds[()], dtype=np.float64) if y_ds is not None else None
        r_sl, c_sl, tf, flip_y = _compute_hdf5_window(x_vals, y_vals, full_shape, bounds=bounds, window=window)

        arr = _apply_fill_value(np.asarray(ds[r_sl, c_sl]), ds)
        if flip_y:
            arr = arr[::-1, :]
        wl_m = _nisar_wavelength_m(hf, base, band, product="GCOV", freq_grp=freq_grp)
        crs = _decode_crs_dataset(fgrp.get("projection"), default="EPSG:4326")

    return RasterProduct(
        array=arr,
        transform=tf,
        crs=crs,
        units="linear_gamma0",
        s1_metadata={"wavelength_m": wl_m, "mission": "NISAR", "band": band},
        metadata={
            "engine": "h5py-nisar-gcov",
            "mission": "NISAR",
            "product_type": "GCOV",
            "band": band,
            "frequency": freq_grp,
            "term": chosen_term,
            "full_shape": list(full_shape),
            "stats": array_stats(arr),
        },
        product_path=path_str,
    )


def read_nisar_gslc(
    path: Union[str, Path, Any],
    *,
    frequency: str = "A",
    polarization: Optional[str] = None,
    bounds: Optional[Tuple[float, float, float, float]] = None,
    window: Optional[Tuple[int, int, int, int]] = None,
) -> RasterProduct:
    """Read an official NASA NISAR Level-2 GSLC geocoded complex SLC HDF5 product (LSAR/SSAR, lazy-sliced)."""
    freq_grp = f"frequency{frequency.strip().upper()}"
    hf, path_str = _open_h5(path)
    label = path_str or "<stream>"
    with hf:
        band, root = _nisar_band_root(hf, "GSLC")
        base = f"{root}/grids/{freq_grp}"
        if base not in hf:
            raise KeyError(f"Group '{base}' not found in NISAR GSLC file: {label}")
        fgrp = hf[base]

        if polarization is not None:
            chosen_pol = polarization.strip().upper()
        else:
            chosen_pol = next(
                (cand for cand in ("HH", "VV", "HV", "VH") if cand in fgrp),
                None,
            )
            if chosen_pol is None:
                raise KeyError(f"No polarization dataset (HH/VV/HV/VH) found under '{base}'.")
        if chosen_pol not in fgrp:
            raise KeyError(f"Polarization dataset '{chosen_pol}' not found under '{base}'.")

        ds = fgrp[chosen_pol]
        full_shape = (int(ds.shape[0]), int(ds.shape[1]))
        x_ds = fgrp.get("xCoordinates")
        y_ds = fgrp.get("yCoordinates")
        x_vals = np.asarray(x_ds[()], dtype=np.float64) if x_ds is not None else None
        y_vals = np.asarray(y_ds[()], dtype=np.float64) if y_ds is not None else None
        r_sl, c_sl, tf, flip_y = _compute_hdf5_window(x_vals, y_vals, full_shape, bounds=bounds, window=window)

        arr = _apply_fill_value(np.asarray(ds[r_sl, c_sl]), ds)
        if flip_y:
            arr = arr[::-1, :]
        wl_m = _nisar_wavelength_m(hf, base, band, product="GSLC", freq_grp=freq_grp)
        crs = _decode_crs_dataset(fgrp.get("projection"), default="EPSG:4326")

    return RasterProduct(
        array=arr,
        transform=tf,
        crs=crs,
        units="complex_slc",
        s1_metadata={"wavelength_m": wl_m, "mission": "NISAR", "band": band},
        metadata={
            "engine": "h5py-nisar-gslc",
            "mission": "NISAR",
            "product_type": "GSLC",
            "band": band,
            "frequency": freq_grp,
            "polarization": chosen_pol,
            "full_shape": list(full_shape),
            "stats": array_stats(arr),
        },
        product_path=path_str,
    )


def read_opera_disp(
    path: Union[str, Path, Any],
    *,
    layer: str = "displacement",
    apply_recommended_mask: bool = False,
    bounds: Optional[Tuple[float, float, float, float]] = None,
    window: Optional[Tuple[int, int, int, int]] = None,
) -> RasterProduct:
    """Read an official NASA OPERA DISP-S1 NetCDF-4/HDF5 surface displacement product (lazy-sliced)."""
    hf, path_str = _open_h5(path)
    label = path_str or "<stream>"
    with hf:
        if layer not in hf:
            raise KeyError(f"Layer '{layer}' not found in OPERA DISP-S1 file: {label}")
        ds = hf[layer]
        full_shape = (int(ds.shape[0]), int(ds.shape[1]))
        x_vals = np.asarray(hf["x"][()], dtype=np.float64) if "x" in hf else None
        y_vals = np.asarray(hf["y"][()], dtype=np.float64) if "y" in hf else None
        r_sl, c_sl, tf, flip_y = _compute_hdf5_window(x_vals, y_vals, full_shape, bounds=bounds, window=window)

        arr = _apply_fill_value(np.asarray(ds[r_sl, c_sl]), ds)
        if apply_recommended_mask and "recommended_mask" in hf and tuple(hf["recommended_mask"].shape) == full_shape:
            rmask = np.asarray(hf["recommended_mask"][r_sl, c_sl])
            arr = np.where(rmask == 0, np.nan, arr)

        raw_units = ds.attrs.get("units", "m")
        if isinstance(raw_units, (bytes, np.bytes_)):
            raw_units = raw_units.decode("utf-8", errors="ignore")
        units = str(raw_units).strip() or "m"

        coh_arr: Optional[np.ndarray] = None
        for cname in ("temporal_coherence", "interferometric_correlation"):
            if cname in hf and tuple(hf[cname].shape) == full_shape:
                cds = hf[cname]
                coh_arr = np.clip(_apply_fill_value(np.asarray(cds[r_sl, c_sl]), cds), 0.0, 1.0)
                break

        if flip_y:
            arr = arr[::-1, :]
            if coh_arr is not None:
                coh_arr = coh_arr[::-1, :]

        s1_meta: Dict[str, Any] = {"mission": "OPERA-DISP-S1"}
        cf_ds = hf.get("/identification/radar_center_frequency")
        if cf_ds is not None:
            try:
                f_hz = float(np.asarray(cf_ds[()]).ravel()[0])
                if np.isfinite(f_hz) and f_hz > 0:
                    s1_meta["wavelength_m"] = SPEED_OF_LIGHT_M_S / f_hz
            except Exception:
                pass
        crs = _decode_crs_dataset(hf.get("spatial_ref"), default="EPSG:4326")

    if coh_arr is not None:
        coh_arr[~np.isfinite(arr)] = np.nan
    return RasterProduct(
        array=arr,
        transform=tf,
        crs=crs,
        units=units,
        coherence=coh_arr,
        s1_metadata=s1_meta,
        metadata={
            "engine": "h5py-opera-disp",
            "mission": "OPERA-DISP-S1",
            "product_type": "DISP-S1",
            "layer": layer,
            "full_shape": list(full_shape),
            "recommended_mask_applied": bool(apply_recommended_mask),
            "coherence_source": "opera_disp" if coh_arr is not None else None,
            "stats": array_stats(arr),
        },
        product_path=path_str,
    )


def read_aria_gunw(
    path: Union[str, Path, Any],
    *,
    layer: str = "unwrappedPhase",
    bounds: Optional[Tuple[float, float, float, float]] = None,
    window: Optional[Tuple[int, int, int, int]] = None,
) -> RasterProduct:
    """Read an official NASA/JPL ARIA S1 GUNW NetCDF-4/HDF5 interferogram product (lazy-sliced)."""
    base = "/science/grids/data"
    hf, path_str = _open_h5(path)
    label = path_str or "<stream>"
    with hf:
        ds_path = f"{base}/{layer}"
        if ds_path not in hf:
            raise KeyError(f"Dataset '{ds_path}' not found in ARIA GUNW file: {label}")
        ds = hf[ds_path]
        full_shape = (int(ds.shape[0]), int(ds.shape[1]))

        x_ds = hf.get(f"{base}/longitude") or hf.get(f"{base}/x") or hf.get("longitude") or hf.get("x")
        y_ds = hf.get(f"{base}/latitude") or hf.get(f"{base}/y") or hf.get("latitude") or hf.get("y")
        x_vals = np.asarray(x_ds[()], dtype=np.float64) if x_ds is not None else None
        y_vals = np.asarray(y_ds[()], dtype=np.float64) if y_ds is not None else None
        r_sl, c_sl, tf, flip_y = _compute_hdf5_window(x_vals, y_vals, full_shape, bounds=bounds, window=window)

        arr = _apply_fill_value(np.asarray(ds[r_sl, c_sl]), ds)
        coh_arr: Optional[np.ndarray] = None
        coh_ds = hf.get(f"{base}/coherence") or hf.get(f"{base}/unfilteredCoherence")
        if coh_ds is not None and tuple(coh_ds.shape) == full_shape:
            coh_arr = np.clip(_apply_fill_value(np.asarray(coh_ds[r_sl, c_sl]), coh_ds), 0.0, 1.0)

        if flip_y:
            arr = arr[::-1, :]
            if coh_arr is not None:
                coh_arr = coh_arr[::-1, :]

        s1_meta: Dict[str, Any] = {"mission": "ARIA-S1-GUNW"}
        cf_ds = hf.get("/science/radarMetaData/centerFrequency")
        if cf_ds is not None:
            try:
                f_hz = float(np.asarray(cf_ds[()]).ravel()[0])
                if np.isfinite(f_hz) and f_hz > 0:
                    s1_meta["wavelength_m"] = SPEED_OF_LIGHT_M_S / f_hz
            except Exception:
                pass
        crs = _decode_crs_dataset(hf.get(f"{base}/crs") or hf.get("spatial_ref"), default="EPSG:4326")

    if coh_arr is not None:
        coh_arr[~np.isfinite(arr)] = np.nan
    return RasterProduct(
        array=arr,
        transform=tf,
        crs=crs,
        units="rad",
        coherence=coh_arr,
        s1_metadata=s1_meta,
        metadata={
            "engine": "h5py-aria-gunw",
            "mission": "ARIA-S1-GUNW",
            "product_type": "GUNW",
            "layer": layer,
            "full_shape": list(full_shape),
            "coherence_source": "aria_gunw" if coh_arr is not None else None,
            "stats": array_stats(arr),
        },
        product_path=path_str,
    )


def _dispatch_hdf5_or_nc(
    path: Path,
    *,
    bounds: Optional[Tuple[float, float, float, float]] = None,
) -> RasterProduct:
    import h5py

    dispatch: Optional[str] = None
    with h5py.File(path, "r") as hf:
        if "/science/LSAR/GUNW" in hf or "/science/SSAR/GUNW" in hf:
            dispatch = "nisar_gunw"
        elif "/science/LSAR/GCOV" in hf or "/science/SSAR/GCOV" in hf:
            dispatch = "nisar_gcov"
        elif "/science/LSAR/GSLC" in hf or "/science/SSAR/GSLC" in hf:
            dispatch = "nisar_gslc"
        elif "/science/grids/data/unwrappedPhase" in hf:
            dispatch = "aria_gunw"
        elif "displacement" in hf and "temporal_coherence" in hf:
            dispatch = "opera_disp"

    if dispatch == "nisar_gunw":
        return read_nisar_gunw(path, bounds=bounds)
    if dispatch == "nisar_gcov":
        return read_nisar_gcov(path, bounds=bounds)
    if dispatch == "nisar_gslc":
        return read_nisar_gslc(path, bounds=bounds)
    if dispatch == "aria_gunw":
        return read_aria_gunw(path, bounds=bounds)
    if dispatch == "opera_disp":
        return read_opera_disp(path, bounds=bounds)
    return _read_hdf5(path)


def read(
    path_or_href: Union[str, Path],
    polarization: str = "VV",
    subswath: str = "IW2",
    *,
    bounds: Optional[Tuple[float, float, float, float]] = None,
    zero_is_nodata: bool = False,
) -> RasterProduct:
    """Read a GeoTIFF/COG/URL (real or complex SLC), MintPy/NISAR HDF5, OPERA/ARIA NetCDF-4, or Sentinel-1 .zip/.SAFE."""
    raw = str(path_or_href).strip()
    if not raw:
        raise ValueError("Input dataset path cannot be empty.")
    if raw.startswith(("http://", "https://")):
        return _read_rasterio(raw, is_remote=True, bounds=bounds, zero_is_nodata=zero_is_nodata)

    p = Path(raw).expanduser()
    if not p.exists():
        raise FileNotFoundError(f"Input dataset not found: {raw}")

    suffix = p.suffix.lower()
    if suffix in (".tif", ".tiff", ".cog", ".vrt", ".img"):
        return _read_rasterio(str(p), is_remote=False, bounds=bounds, zero_is_nodata=zero_is_nodata)
    if suffix in (".h5", ".he5", ".hdf5", ".nc", ".nc4"):
        return _dispatch_hdf5_or_nc(p, bounds=bounds)
    if suffix == ".zip":
        return _read_s1_zip(p, polarization=polarization, subswath=subswath)
    if p.is_dir() and suffix == ".safe":
        return _read_s1_safe(p, polarization=polarization, subswath=subswath)
    raise ValueError(f"Unsupported input format: '{p.name}'")


def read_interferogram(
    phase_path: Union[str, Path],
    coherence_path: Optional[Union[str, Path]] = None,
    *,
    bounds: Optional[Tuple[float, float, float, float]] = None,
    zero_is_nodata: bool = True,
    wavelength_m: Optional[float] = None,
) -> RasterProduct:
    """Load a real wrapped interferometric phase GeoTIFF (radians) and optional coherence raster."""
    phase_prod = read(phase_path, bounds=bounds, zero_is_nodata=zero_is_nodata)
    arr = np.asarray(phase_prod.array, dtype=np.float64)
    valid = np.isfinite(arr)
    if valid.any():
        pmin = float(np.nanmin(arr[valid]))
        pmax = float(np.nanmax(arr[valid]))
        if pmin < -np.pi - 1e-3 or pmax > np.pi + 1e-3:
            wrapped = np.angle(np.exp(1j * np.nan_to_num(arr, nan=0.0)))
            wrapped[~valid] = np.nan
            arr = wrapped

    s1_meta = dict(phase_prod.s1_metadata)
    if wavelength_m is not None:
        s1_meta["wavelength_m"] = float(wavelength_m)

    coh_arr: Optional[np.ndarray] = None
    meta: Dict[str, Any] = dict(phase_prod.metadata)
    meta["mode"] = "wrapped_phase_file"

    if coherence_path is not None:
        coh_prod = read(coherence_path, bounds=bounds, zero_is_nodata=False)
        coh_aligned = align_to_grid(coh_prod, phase_prod).astype(np.float64)
        coh_dtype = str(coh_prod.metadata.get("dtype") or "").lower()
        coh_fin = np.isfinite(coh_aligned)
        scaled_from_uint8 = bool(
            coh_dtype == "uint8"
            or (coh_fin.any() and float(np.nanmax(coh_aligned[coh_fin])) > 1.01)
        )
        if scaled_from_uint8:
            coh_aligned = coh_aligned / 255.0
        coh_arr = np.clip(coh_aligned, 0.0, 1.0)
        coh_arr[~valid] = np.nan
        meta["coherence_source"] = "file"
        meta["coherence_scaled_from_uint8"] = scaled_from_uint8
        meta["mean_coherence"] = round(float(np.nanmean(coh_arr)), 4) if np.isfinite(coh_arr).any() else 0.0

    meta["stats"] = array_stats(arr)
    return RasterProduct(
        array=arr,
        transform=phase_prod.transform,
        crs=phase_prod.crs,
        units="rad",
        coherence=coh_arr,
        metadata=meta,
        product_path=phase_prod.product_path,
        s1_metadata=s1_meta,
    )


def align_to_grid(src: RasterProduct, ref: RasterProduct) -> np.ndarray:
    """Reproject/align ``src.array`` onto ``ref`` grid (handles complex and real arrays)."""
    from rasterio.transform import Affine
    from rasterio.warp import Resampling, reproject

    same_shape = src.array.shape == ref.array.shape
    same_crs = src.crs.upper() == ref.crs.upper()
    same_tf = max(abs(a - b) for a, b in zip(src.transform, ref.transform)) <= 1e-9
    if same_shape and same_crs and same_tf:
        return src.array.copy()

    src_aff = Affine.from_gdal(*src.transform)
    ref_aff = Affine.from_gdal(*ref.transform)

    def _warp_real(band: np.ndarray) -> np.ndarray:
        dst = np.full(ref.shape, np.nan, dtype=np.float64)
        reproject(
            source=band.astype(np.float64),
            destination=dst,
            src_transform=src_aff,
            src_crs=src.crs,
            dst_transform=ref_aff,
            dst_crs=ref.crs,
            src_nodata=np.nan,
            dst_nodata=np.nan,
            resampling=Resampling.bilinear,
        )
        return dst

    if src.is_complex:
        return _warp_real(src.array.real) + 1j * _warp_real(src.array.imag)
    return _warp_real(src.array)


def write_geotiff(product: RasterProduct, out_path: Union[str, Path]) -> Path:
    """Write a RasterProduct to an LZW-compressed GeoTIFF (float32 or complex64)."""
    import rasterio
    from rasterio.transform import Affine

    dst_path = Path(out_path).expanduser()
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tf = Affine.from_gdal(*product.transform)
    if product.is_complex:
        arr = np.asarray(product.array, dtype=np.complex64)
        dtype = "complex64"
        nodata = None
    else:
        arr = np.asarray(product.array, dtype=np.float32)
        dtype = "float32"
        nodata = float("nan")

    with rasterio.open(
        dst_path,
        "w",
        driver="GTiff",
        height=arr.shape[0],
        width=arr.shape[1],
        count=1,
        dtype=dtype,
        crs=product.crs or "EPSG:4326",
        transform=tf,
        nodata=nodata,
        compress="lzw",
    ) as dst:
        dst.write(arr, 1)
        from . import __version__

        tags: Dict[str, str] = {
            "SOFTWARE": "sarlab",
            "SARLAB_VERSION": str(__version__),
            "UNITS": str(product.units or ""),
        }
        if product.metadata.get("engine"):
            tags["ENGINE"] = str(product.metadata["engine"])
        if product.s1_metadata.get("wavelength_m") is not None:
            tags["WAVELENGTH_M"] = str(product.s1_metadata["wavelength_m"])
        if "is_detrended_residual" in product.metadata:
            tags["IS_DETRENDED_RESIDUAL"] = str(bool(product.metadata["is_detrended_residual"]))
        dst.update_tags(**tags)
    return dst_path


def write_geojson(product: VectorProduct, out_path: Union[str, Path]) -> Path:
    """Write a VectorProduct FeatureCollection to GeoJSON."""
    dst_path = Path(out_path).expanduser()
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    dst_path.write_text(json.dumps(product.geojson), encoding="utf-8")
    return dst_path


def load_gacos_ztd(ztd_path: Union[str, Path]) -> Tuple[np.ndarray, Tuple[float, float, float, float, float, float]]:
    """Load a GACOS binary Zenith Total Delay file (`.ztd` + `.ztd.rsc`)."""
    p = Path(ztd_path).expanduser()
    rsc_path = Path(str(p) + ".rsc")
    if not p.is_file() or not rsc_path.is_file():
        raise FileNotFoundError(f"GACOS ZTD file or .rsc sidecar missing: {p}")

    rsc: Dict[str, str] = {}
    for line in rsc_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) >= 2:
            rsc[parts[0]] = parts[1]

    width = int(rsc["WIDTH"])
    length = int(rsc["FILE_LENGTH"])
    x_first = float(rsc["X_FIRST"])
    y_first = float(rsc["Y_FIRST"])
    x_step = float(rsc["X_STEP"])
    y_step = float(rsc["Y_STEP"])
    data = np.fromfile(p, dtype=np.float32).reshape(length, width).astype(np.float64)
    tf = (x_first, abs(x_step), 0.0, y_first, 0.0, -abs(y_step))
    return data, tf


__all__ = [
    "align_to_grid",
    "bounds_from_gdal_transform",
    "load_gacos_ztd",
    "parse_s1_annotation_xml",
    "read",
    "read_aria_gunw",
    "read_interferogram",
    "read_nisar_gcov",
    "read_nisar_gslc",
    "read_nisar_gunw",
    "read_opera_disp",
    "write_geojson",
    "write_geotiff",
]
