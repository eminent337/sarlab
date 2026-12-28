"""Core data structures and physical constants for sarlab."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Speed of light (m/s) and Sentinel-1 C-band radar wavelength (meters)
SPEED_OF_LIGHT_M_S = 299792458.0
SENTINEL1_WAVELENGTH_M = 0.05546576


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
