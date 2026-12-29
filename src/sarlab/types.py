"""Core data structures and physical constants for sarlab."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

# Speed of light (m/s) and radar wavelengths (meters)
SPEED_OF_LIGHT_M_S = 299792458.0
SENTINEL1_WAVELENGTH_M = 0.05546576
NISAR_LBAND_WAVELENGTH_M = 0.2384


def array_stats(arr: np.ndarray) -> Dict[str, Any]:
    """Compute finite summary statistics for a 2-D numeric array (magnitude if complex)."""
    data = np.abs(arr) if np.iscomplexobj(arr) else arr
    finite = data[np.isfinite(data)]
    shape = [int(arr.shape[0]), int(arr.shape[1])] if arr.ndim == 2 else list(arr.shape)
    if finite.size == 0:
        return {
            "shape": shape,
            "valid_pixels": 0,
            "min": None,
            "max": None,
            "mean": None,
            "std": None,
        }
    return {
        "shape": shape,
        "valid_pixels": int(finite.size),
        "min": round(float(np.min(finite)), 6),
        "max": round(float(np.max(finite)), 6),
        "mean": round(float(np.mean(finite)), 6),
        "std": round(float(np.std(finite)), 6),
    }


def bounds_from_gdal_transform(
    transform: Tuple[float, ...], shape: Tuple[int, int]
) -> Tuple[float, float, float, float]:
    """Compute (minx, miny, maxx, maxy) from a GDAL 6-tuple transform and (H, W) shape."""
    h, w = shape
    c, a, b, f, d, e = (float(x) for x in transform[:6])
    xs = [c, c + w * a, c + h * b, c + w * a + h * b]
    ys = [f, f + w * d, f + h * e, f + w * d + h * e]
    return (
        round(min(xs), 6),
        round(min(ys), 6),
        round(max(xs), 6),
        round(max(ys), 6),
    )


@dataclass
class LOSGeometry:
    """Right-looking radar LOS geometry (MintPy-compatible sign convention)."""

    orbit_direction: str = "ASCENDING"
    incidence_angle_deg: float = 39.0
    azimuth_angle_deg: float = -13.0  # Flight heading CW from North (deg)

    @property
    def incidence_rad(self) -> float:
        return math.radians(self.incidence_angle_deg)

    @property
    def azimuth_rad(self) -> float:
        return math.radians(self.azimuth_angle_deg)

    def unit_vector(self) -> Tuple[float, float, float]:
        """Return (East, North, Up) LOS unit vector; positive = motion toward satellite."""
        inc = self.incidence_rad
        az = self.azimuth_rad
        e = -math.sin(inc) * math.cos(az)
        n = math.sin(inc) * math.sin(az)
        u = math.cos(inc)
        return (e, n, u)


S1_ASCENDING = LOSGeometry("ASCENDING", incidence_angle_deg=39.0, azimuth_angle_deg=-13.0)
S1_DESCENDING = LOSGeometry("DESCENDING", incidence_angle_deg=39.0, azimuth_angle_deg=-167.0)


@dataclass
class OrbitStateVector:
    """Single ECEF satellite orbit state vector from Sentinel-1 POEORB/RESORB."""

    utc_iso: str
    timestamp_s: float
    x: float
    y: float
    z: float
    vx: float
    vy: float
    vz: float

    def position(self) -> np.ndarray:
        return np.array([self.x, self.y, self.z], dtype=np.float64)

    def velocity(self) -> np.ndarray:
        return np.array([self.vx, self.vy, self.vz], dtype=np.float64)


@dataclass
class OrbitTrack:
    """Collection of time-ordered ECEF orbit state vectors."""

    mission: str
    reference_utc: str
    vectors: List[OrbitStateVector]

    @property
    def times_s(self) -> np.ndarray:
        return np.array([v.timestamp_s for v in self.vectors], dtype=np.float64)

    @property
    def positions(self) -> np.ndarray:
        return np.array([[v.x, v.y, v.z] for v in self.vectors], dtype=np.float64)

    @property
    def velocities(self) -> np.ndarray:
        return np.array([[v.vx, v.vy, v.vz] for v in self.vectors], dtype=np.float64)


@dataclass
class RasterProduct:
    """In-memory georeferenced raster (real or complex SLC) passed across operators."""

    array: np.ndarray
    transform: Tuple[float, float, float, float, float, float] = (0.0, 1.0, 0.0, 0.0, 0.0, -1.0)
    crs: str = "EPSG:4326"
    units: str = "raw"
    coherence: Optional[np.ndarray] = None
    reference_array: Optional[np.ndarray] = None
    s1_metadata: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    product_path: Optional[str] = None

    @property
    def shape(self) -> Tuple[int, int]:
        return (int(self.array.shape[0]), int(self.array.shape[1]))

    @property
    def is_complex(self) -> bool:
        return bool(np.iscomplexobj(self.array))

    @property
    def bounds(self) -> List[float]:
        return list(bounds_from_gdal_transform(self.transform, self.shape))

    def stats(self) -> Dict[str, Any]:
        return array_stats(self.array)

    def with_array(
        self,
        array: np.ndarray,
        *,
        transform: Optional[Tuple[float, float, float, float, float, float]] = None,
        crs: Optional[str] = None,
        units: Optional[str] = None,
        coherence: Optional[np.ndarray] = None,
        keep_coherence: bool = True,
        reference_array: Optional[np.ndarray] = None,
        keep_reference: bool = False,
        **extra_meta: Any,
    ) -> "RasterProduct":
        """Return a derived product preserving georeferencing and metadata."""
        merged_meta = {**self.metadata, **extra_meta}
        return RasterProduct(
            array=array,
            transform=transform if transform is not None else self.transform,
            crs=crs if crs is not None else self.crs,
            units=units if units is not None else self.units,
            coherence=coherence if coherence is not None else (self.coherence if keep_coherence else None),
            reference_array=reference_array if reference_array is not None else (self.reference_array if keep_reference else None),
            s1_metadata=dict(self.s1_metadata),
            metadata=merged_meta,
            product_path=self.product_path,
        )


@dataclass
class VectorProduct:
    """In-memory GeoJSON FeatureCollection produced by SAR analytics or PS extraction."""

    geojson: Dict[str, Any]
    crs: str = "EPSG:4326"
    metadata: Dict[str, Any] = field(default_factory=dict)
    product_path: Optional[str] = None

    @property
    def feature_count(self) -> int:
        feats = self.geojson.get("features") if isinstance(self.geojson, dict) else None
        return len(feats) if isinstance(feats, list) else 0


@dataclass
class TimeSeriesProduct:
    """In-memory multi-epoch InSAR cumulative displacement time series & velocity product."""

    dates: List[str]
    displacement: np.ndarray  # (T, H, W) cumulative LOS displacement in mm
    velocity: np.ndarray  # (H, W) linear velocity in mm/yr
    velocity_std: np.ndarray  # (H, W) formal OLS velocity standard error in mm/yr
    temporal_coherence: np.ndarray  # (H, W) MintPy gamma_temp in [0, 1]
    transform: Tuple[float, float, float, float, float, float] = (0.0, 1.0, 0.0, 0.0, 0.0, -1.0)
    crs: str = "EPSG:4326"
    units: str = "mm"
    reference_point: Optional[Tuple[int, int]] = None
    s1_metadata: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def shape(self) -> Tuple[int, int, int]:
        return (int(self.displacement.shape[0]), int(self.displacement.shape[1]), int(self.displacement.shape[2]))

    @property
    def spatial_shape(self) -> Tuple[int, int]:
        return (int(self.displacement.shape[1]), int(self.displacement.shape[2]))

    @property
    def bounds(self) -> List[float]:
        return list(bounds_from_gdal_transform(self.transform, self.spatial_shape))

    def to_velocity_product(self) -> RasterProduct:
        """Export the linear velocity map (mm/yr) with temporal coherence attached."""
        std_fin = self.velocity_std[np.isfinite(self.velocity_std)]
        extra = {
            **self.metadata,
            "dataset": "velocity",
            "velocity_std_mean_mm_yr": round(float(np.mean(std_fin)), 4) if std_fin.size else None,
            "stats": array_stats(self.velocity),
        }
        return RasterProduct(
            array=np.asarray(self.velocity, dtype=np.float64),
            transform=self.transform,
            crs=self.crs,
            units="mm/yr",
            coherence=np.asarray(self.temporal_coherence, dtype=np.float64),
            s1_metadata=dict(self.s1_metadata),
            metadata=extra,
        )

    def to_velocity_std_product(self) -> RasterProduct:
        """Export the formal OLS velocity uncertainty map (mm/yr)."""
        return RasterProduct(
            array=np.asarray(self.velocity_std, dtype=np.float64),
            transform=self.transform,
            crs=self.crs,
            units="mm/yr",
            s1_metadata=dict(self.s1_metadata),
            metadata={
                **self.metadata,
                "dataset": "velocity_std",
                "stats": array_stats(self.velocity_std),
            },
        )

    def point_timeseries(self, lon: float, lat: float) -> Dict[str, Any]:
        """Sample the cumulative displacement time series at a geographic (lon, lat) coordinate."""
        from rasterio.transform import Affine

        aff = Affine.from_gdal(*self.transform)
        inv = ~aff
        lx, ly = float(lon), float(lat)
        col_f = inv.a * lx + inv.b * ly + inv.c
        row_f = inv.d * lx + inv.e * ly + inv.f
        col = int(math.floor(col_f))
        row = int(math.floor(row_f))
        h, w = self.spatial_shape
        if row < 0 or row >= h or col < 0 or col >= w:
            raise IndexError(
                f"Coordinate ({lon}, {lat}) falls outside grid bounds {self.bounds}."
            )
        series = self.displacement[:, row, col]
        vel = float(self.velocity[row, col])
        vstd = float(self.velocity_std[row, col])
        tcoh = float(self.temporal_coherence[row, col])
        return {
            "lon": float(lon),
            "lat": float(lat),
            "row": row,
            "col": col,
            "dates": list(self.dates),
            "displacement_mm": [None if not math.isfinite(float(v)) else round(float(v), 4) for v in series],
            "velocity_mm_yr": None if not math.isfinite(vel) else round(vel, 4),
            "velocity_std_mm_yr": None if not math.isfinite(vstd) else round(vstd, 4),
            "temporal_coherence": None if not math.isfinite(tcoh) else round(tcoh, 4),
        }

    def save_hdf5(self, out_path: Union[str, Path]) -> Path:
        """Write a MintPy / CF-compatible HDF5 time-series archive."""
        import h5py

        dst_path = Path(out_path).expanduser()
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        x_first, x_step, _rx, y_first, _ry, y_step = (float(x) for x in self.transform[:6])
        with h5py.File(dst_path, "w") as hf:
            dt_bytes = np.array([d.replace("-", "").encode("ascii") for d in self.dates], dtype="S8")
            hf.create_dataset("date", data=dt_bytes)
            ts_ds = hf.create_dataset("timeseries", data=np.asarray(self.displacement, dtype=np.float32), compression="gzip")
            ts_ds.attrs["UNIT"] = self.units or "mm"
            v_ds = hf.create_dataset("velocity", data=np.asarray(self.velocity, dtype=np.float32), compression="gzip")
            v_ds.attrs["UNIT"] = "mm/yr"
            vs_ds = hf.create_dataset("velocityStd", data=np.asarray(self.velocity_std, dtype=np.float32), compression="gzip")
            vs_ds.attrs["UNIT"] = "mm/yr"
            tc_ds = hf.create_dataset("temporalCoherence", data=np.asarray(self.temporal_coherence, dtype=np.float32), compression="gzip")
            tc_ds.attrs["UNIT"] = "1"

            hf.attrs["X_FIRST"] = x_first
            hf.attrs["X_STEP"] = x_step
            hf.attrs["Y_FIRST"] = y_first
            hf.attrs["Y_STEP"] = y_step
            hf.attrs["UNIT"] = "mm/yr"
            hf.attrs["TIMESERIES_UNIT"] = self.units or "mm"
            hf.attrs["CRS"] = str(self.crs or "EPSG:4326")
            if self.reference_point is not None:
                hf.attrs["REF_Y"] = int(self.reference_point[0])
                hf.attrs["REF_X"] = int(self.reference_point[1])
            wl = self.s1_metadata.get("wavelength_m")
            if wl is not None:
                hf.attrs["WAVELENGTH"] = float(wl)
            hf.attrs["SOFTWARE"] = "sarlab"
        return dst_path
