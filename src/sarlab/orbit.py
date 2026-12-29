"""Sentinel-1 POEORB / RESORB orbit file (.EOF) parsing and cubic Hermite interpolation."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Tuple, Union

import numpy as np

from .types import OrbitStateVector, OrbitTrack


def _parse_utc(raw: str) -> Tuple[str, float]:
    text = raw.strip()
    if text.startswith("UTC="):
        text = text[4:]
    # Trim fractional seconds beyond microseconds (Python datetime precision)
    if "." in text:
        head, frac = text.split(".", 1)
        frac_digits = "".join(ch for ch in frac if ch.isdigit())
        text_norm = f"{head}.{frac_digits[:6].ljust(6, '0')}+00:00"
        dt = datetime.fromisoformat(text_norm)
    else:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
    return dt.isoformat(), dt.timestamp()


def _child_text(elem: ET.Element, target_tag: str) -> str:
    for child in elem:
        if child.tag.split("}")[-1] == target_tag:
            return (child.text or "").strip()
    return ""


def parse_poeorb_eof(eof_source: Union[str, Path, bytes]) -> OrbitTrack:
    """Parse an ESA Sentinel-1 AUX_POEORB / AUX_RESORB `.EOF` XML orbit file."""
    if isinstance(eof_source, bytes):
        data = eof_source
    else:
        data = Path(eof_source).expanduser().read_bytes()

    try:
        root = ET.fromstring(data)
    except ET.ParseError as exc:
        raise ValueError(f"Invalid Sentinel-1 orbit EOF XML: {exc}") from exc

    mission = "SENTINEL-1"
    for elem in root.iter():
        if elem.tag.split("}")[-1] == "Mission" and elem.text and elem.text.strip():
            mission = elem.text.strip()
            break

    vectors: List[OrbitStateVector] = []
    for elem in root.iter():
        if elem.tag.split("}")[-1] != "OSV":
            continue
        utc_raw = _child_text(elem, "UTC")
        if not utc_raw:
            continue
        utc_iso, ts = _parse_utc(utc_raw)
        vectors.append(
            OrbitStateVector(
                utc_iso=utc_iso,
                timestamp_s=ts,
                x=float(_child_text(elem, "X")),
                y=float(_child_text(elem, "Y")),
                z=float(_child_text(elem, "Z")),
                vx=float(_child_text(elem, "VX")),
                vy=float(_child_text(elem, "VY")),
                vz=float(_child_text(elem, "VZ")),
            )
        )

    if len(vectors) < 2:
        raise ValueError(f"Orbit EOF file contains fewer than 2 OSV entries (found {len(vectors)}).")

    vectors.sort(key=lambda v: v.timestamp_s)
    return OrbitTrack(mission=mission, reference_utc=vectors[0].utc_iso, vectors=vectors)


def interpolate_orbit_hermite(
    track: OrbitTrack, query_times_s: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate exact piecewise cubic Hermite ECEF positions (m) and velocities (m/s).

    Raises ValueError if any query timestamp lies outside the track OSV time span.
    """
    t = track.times_s
    p = track.positions
    v = track.velocities
    q = np.atleast_1d(np.asarray(query_times_s, dtype=np.float64))

    if np.any(q < t[0]) or np.any(q > t[-1]):
        raise ValueError(
            f"Query time outside orbit OSV span [{t[0]:.3f}, {t[-1]:.3f}] s."
        )

    # Interval index i such that t[i] <= q <= t[i+1]
    idx = np.searchsorted(t, q, side="right") - 1
    idx = np.clip(idx, 0, len(t) - 2)

    t0 = t[idx]
    t1 = t[idx + 1]
    dt = t1 - t0
    if np.any(dt <= 0.0):
        raise ValueError("Orbit state vector timestamps must be strictly increasing.")

    u = (q - t0) / dt  # [N]
    u2 = u * u
    u3 = u2 * u

    # Cubic Hermite basis functions and derivatives w.r.t. u
    h00 = (2.0 * u3 - 3.0 * u2 + 1.0)[:, None]
    h10 = (u3 - 2.0 * u2 + u)[:, None]
    h01 = (-2.0 * u3 + 3.0 * u2)[:, None]
    h11 = (u3 - u2)[:, None]

    dh00 = (6.0 * u2 - 6.0 * u)[:, None]
    dh10 = (3.0 * u2 - 4.0 * u + 1.0)[:, None]
    dh01 = (-6.0 * u2 + 6.0 * u)[:, None]
    dh11 = (3.0 * u2 - 2.0 * u)[:, None]

    dt_col = dt[:, None]
    p0, p1 = p[idx], p[idx + 1]
    v0, v1 = v[idx], v[idx + 1]

    pos_out = h00 * p0 + h10 * dt_col * v0 + h01 * p1 + h11 * dt_col * v1
    vel_out = (dh00 * p0 + dh10 * dt_col * v0 + dh01 * p1 + dh11 * dt_col * v1) / dt_col
    return pos_out, vel_out


def interpolate_orbit_hermite_pva(
    track: OrbitTrack, query_times_s: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate cubic Hermite ECEF position (m), velocity (m/s), and acceleration (m/s^2).

    Raises ValueError if any query timestamp lies outside the track OSV time span.
    """
    t = track.times_s
    p = track.positions
    v = track.velocities
    q = np.atleast_1d(np.asarray(query_times_s, dtype=np.float64))

    if np.any(q < t[0]) or np.any(q > t[-1]):
        raise ValueError(
            f"Query time outside orbit OSV span [{t[0]:.3f}, {t[-1]:.3f}] s."
        )

    idx = np.searchsorted(t, q, side="right") - 1
    idx = np.clip(idx, 0, len(t) - 2)

    t0 = t[idx]
    t1 = t[idx + 1]
    dt = t1 - t0
    if np.any(dt <= 0.0):
        raise ValueError("Orbit state vector timestamps must be strictly increasing.")

    u = (q - t0) / dt
    u2 = u * u
    u3 = u2 * u

    h00 = (2.0 * u3 - 3.0 * u2 + 1.0)[:, None]
    h10 = (u3 - 2.0 * u2 + u)[:, None]
    h01 = (-2.0 * u3 + 3.0 * u2)[:, None]
    h11 = (u3 - u2)[:, None]

    dh00 = (6.0 * u2 - 6.0 * u)[:, None]
    dh10 = (3.0 * u2 - 4.0 * u + 1.0)[:, None]
    dh01 = (-6.0 * u2 + 6.0 * u)[:, None]
    dh11 = (3.0 * u2 - 2.0 * u)[:, None]

    ddh00 = (12.0 * u - 6.0)[:, None]
    ddh10 = (6.0 * u - 4.0)[:, None]
    ddh01 = (-12.0 * u + 6.0)[:, None]
    ddh11 = (6.0 * u - 2.0)[:, None]

    dt_col = dt[:, None]
    p0, p1 = p[idx], p[idx + 1]
    v0, v1 = v[idx], v[idx + 1]

    pos_out = h00 * p0 + h10 * dt_col * v0 + h01 * p1 + h11 * dt_col * v1
    vel_out = (dh00 * p0 + dh10 * dt_col * v0 + dh01 * p1 + dh11 * dt_col * v1) / dt_col
    acc_out = (ddh00 * p0 + ddh10 * dt_col * v0 + ddh01 * p1 + ddh11 * dt_col * v1) / (dt_col * dt_col)
    return pos_out, vel_out, acc_out


__all__ = [
    "compute_perpendicular_baseline",
    "interpolate_orbit_hermite",
    "interpolate_orbit_hermite_pva",
    "parse_poeorb_eof",
]


def compute_perpendicular_baseline(
    ref_pos: np.ndarray,
    ref_vel: np.ndarray,
    sec_pos: np.ndarray,
    target_ecef: np.ndarray,
) -> float:
    """Compute signed geometric perpendicular baseline B_perp (meters) in ECEF.

    Projects the baseline vector ``b = sec_pos - ref_pos`` onto the unit vector
    perpendicular to both the satellite velocity (along-track) and the LOS vector.
    """
    rp = np.asarray(ref_pos, dtype=np.float64)
    rv = np.asarray(ref_vel, dtype=np.float64)
    sp = np.asarray(sec_pos, dtype=np.float64)
    tg = np.asarray(target_ecef, dtype=np.float64)

    los = tg - rp
    los_norm = float(np.linalg.norm(los))
    vel_norm = float(np.linalg.norm(rv))
    if los_norm < 1e-6 or vel_norm < 1e-6:
        raise ValueError("Degenerate LOS or velocity vector for baseline calculation.")

    los_hat = los / los_norm
    v_hat = rv / vel_norm
    # Perpendicular-to-LOS vector in zero-Doppler cross-track plane
    perp_dir = np.cross(v_hat, los_hat)
    perp_norm = float(np.linalg.norm(perp_dir))
    if perp_norm < 1e-6:
        raise ValueError("Velocity and LOS vectors are collinear.")
    perp_hat = perp_dir / perp_norm

    b = sp - rp
    return float(np.dot(b, perp_hat))
