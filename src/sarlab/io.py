"""Raster, HDF5 MintPy, and Sentinel-1 .SAFE/.zip I/O with grid alignment."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np

from .types import (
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


def read(
    path_or_href: Union[str, Path],
    polarization: str = "VV",
    subswath: str = "IW2",
    *,
    bounds: Optional[Tuple[float, float, float, float]] = None,
    zero_is_nodata: bool = False,
) -> RasterProduct:
    """Read a GeoTIFF/COG/URL (real or complex SLC), MintPy HDF5, or Sentinel-1 .zip/.SAFE."""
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
    if suffix in (".h5", ".he5", ".hdf5"):
        return _read_hdf5(p)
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
    "read_interferogram",
    "write_geojson",
    "write_geotiff",
]
