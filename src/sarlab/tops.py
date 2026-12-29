"""Phase 2 adapter for raw Level-1 Sentinel-1 IW TOPS SLC processing (zero Java)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np

from .io import read
from .orbit import compute_perpendicular_baseline, interpolate_orbit_hermite, parse_poeorb_eof


def _has_module(name: str) -> bool:
    try:
        __import__(name)
        return True
    except ImportError:
        return False


def probe_tops_backends() -> Dict[str, Any]:
    """Report installed optional Python/C backends for MCF unwrapping and TOPS SLC ESD."""
    return {
        "sarlab_native_tops": True,
        "snaphu": _has_module("snaphu"),
        "pygmtsar": _has_module("pygmtsar"),
        "dolphin": _has_module("dolphin"),
        "isce3": _has_module("isce3"),
    }


def prepare_tops_slc_pair(
    primary_safe_or_zip: Union[str, Path],
    secondary_safe_or_zip: Union[str, Path],
    dem_path: Union[str, Path],
    orbit_eof_primary: Optional[Union[str, Path]] = None,
    orbit_eof_secondary: Optional[Union[str, Path]] = None,
    target_ecef: Optional[np.ndarray] = None,
    subswath: str = "IW2",
    polarization: str = "VV",
) -> Dict[str, Any]:
    """Validate raw Sentinel-1 TOPS SLC inputs, parse XML/POEORB metadata, and report backend readiness."""
    p_path = Path(primary_safe_or_zip).expanduser()
    s_path = Path(secondary_safe_or_zip).expanduser()
    d_path = Path(dem_path).expanduser()
    for label, p in (("primary", p_path), ("secondary", s_path), ("dem", d_path)):
        if not p.exists():
            raise FileNotFoundError(f"{label} input not found: {p}")

    p_meta = read(p_path, polarization=polarization, subswath=subswath).s1_metadata
    s_meta = read(s_path, polarization=polarization, subswath=subswath).s1_metadata

    b_perp_m: Optional[float] = None
    if orbit_eof_primary and orbit_eof_secondary:
        tr1 = parse_poeorb_eof(orbit_eof_primary)
        tr2 = parse_poeorb_eof(orbit_eof_secondary)
        t_mid1 = float(0.5 * (tr1.times_s[0] + tr1.times_s[-1]))
        t_mid2 = float(0.5 * (tr2.times_s[0] + tr2.times_s[-1]))
        pos1, vel1 = interpolate_orbit_hermite(tr1, np.array([t_mid1]))
        pos2, _vel2 = interpolate_orbit_hermite(tr2, np.array([t_mid2]))
        if target_ecef is not None:
            b_perp_m = round(compute_perpendicular_baseline(pos1[0], vel1[0], pos2[0], target_ecef), 3)

    backends = probe_tops_backends()
    ready_engine = (
        "sarlab-native-tops"
        if backends.get("sarlab_native_tops")
        else ("isce3" if backends["isce3"] else ("pygmtsar" if backends["pygmtsar"] else None))
    )
    return {
        "primary": str(p_path),
        "secondary": str(s_path),
        "dem": str(d_path),
        "subswath": subswath,
        "polarization": polarization,
        "primary_metadata": p_meta,
        "secondary_metadata": s_meta,
        "perpendicular_baseline_m": b_perp_m,
        "tops_backends": backends,
        "ready_engine": ready_engine,
        "note": (
            f"Ready for full TOPS Range-Doppler + ESD coregistration via {ready_engine}."
            if ready_engine
            else "No TOPS ESD backend installed (PyGMTSAR/ISCE3). Install with: pip install 'sarlab[tops]'"
        ),
    }


__all__ = ["prepare_tops_slc_pair", "probe_tops_backends"]
