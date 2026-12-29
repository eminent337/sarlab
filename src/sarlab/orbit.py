"""Sentinel-1 POEORB / RESORB orbit file (.EOF) parsing and cubic Hermite interpolation."""

from __future__ import annotations

import re
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import List, Optional, Tuple, Union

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


_EOF_NAME_RE = re.compile(
    r"(S1[ABCD])_OPER_AUX_(POEORB|RESORB)_OPOD_(\d{8}T\d{6})_V(\d{8}T\d{6})_(\d{8}T\d{6})\.EOF(?:\.zip)?",
    re.IGNORECASE,
)


def _normalize_s1_mission(mission: str) -> str:
    raw = str(mission or "").strip().upper().replace("-", "").replace("_", "")
    if raw in ("S1A", "SENTINEL1A"):
        return "S1A"
    if raw in ("S1B", "SENTINEL1B"):
        return "S1B"
    if raw in ("S1C", "SENTINEL1C"):
        return "S1C"
    if raw in ("S1D", "SENTINEL1D"):
        return "S1D"
    raise ValueError(f"Unsupported Sentinel-1 mission identifier: {mission!r}")


def _parse_sensing_datetime(sensing_time: Union[str, datetime, float, int]) -> datetime:
    if isinstance(sensing_time, datetime):
        return sensing_time.astimezone(timezone.utc) if sensing_time.tzinfo else sensing_time.replace(tzinfo=timezone.utc)
    if isinstance(sensing_time, (int, float, np.floating, np.integer)):
        return datetime.fromtimestamp(float(sensing_time), tz=timezone.utc)
    _iso, ts = _parse_utc(str(sensing_time))
    return datetime.fromtimestamp(ts, tz=timezone.utc)


def _parse_compact_utc(stamp: str) -> float:
    return datetime.strptime(stamp, "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc).timestamp()


def _parse_eof_validity(filename: str) -> Optional[Tuple[str, str, float, float, float]]:
    """Return ``(mission, aux_type, gen_ts, v_start_s, v_end_s)`` or ``None``."""
    m = _EOF_NAME_RE.search(filename)
    if not m:
        return None
    mission = m.group(1).upper()
    aux_type = m.group(2).upper()
    gen_ts = _parse_compact_utc(m.group(3))
    v_start = _parse_compact_utc(m.group(4))
    v_end = _parse_compact_utc(m.group(5))
    return mission, aux_type, gen_ts, v_start, v_end


def _month_candidates(dt_utc: datetime) -> List[Tuple[int, int]]:
    months = [(dt_utc.year, dt_utc.month)]
    if dt_utc.day <= 2:
        prev = dt_utc.replace(day=1) - timedelta(days=1)
        months.append((prev.year, prev.month))
    if dt_utc.day >= 28:
        nxt = (dt_utc.replace(day=28) + timedelta(days=5)).replace(day=1)
        months.append((nxt.year, nxt.month))
    # Preserve order while deduplicating
    out: List[Tuple[int, int]] = []
    for ym in months:
        if ym not in out:
            out.append(ym)
    return out


def _http_get_bytes(url: str, timeout_s: float) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "sarlab/0.4.0"})
    with urllib.request.urlopen(req, timeout=float(timeout_s)) as resp:
        return resp.read()


def fetch_s1_orbit(
    mission: str,
    sensing_time: Union[str, datetime, float, int],
    *,
    orbit_type: str = "auto",
    cache_dir: Optional[Union[str, Path]] = None,
    timeout_s: float = 30.0,
    pad_s: float = 300.0,
) -> Path:
    """Auto-download & cache ESA Sentinel-1 ``AUX_POEORB`` / ``AUX_RESORB`` ``.EOF`` orbit file.

    Checks local cache first (100% offline-friendly), then queries:
      1. ESA STEP public mirror (``step.esa.int/auxdata/orbits/Sentinel-1/...``, zero login)
      2. NASA ASF public mirror (``s1qc.asf.alaska.edu/aux_poeorb|aux_resorb/``, zero login)
    """
    m_code = _normalize_s1_mission(mission)
    dt_utc = _parse_sensing_datetime(sensing_time)
    t_s = dt_utc.timestamp()
    pad = float(pad_s)

    mode = str(orbit_type or "auto").strip().upper()
    if mode == "AUTO":
        aux_types = ("POEORB", "RESORB")
    elif mode in ("POEORB", "RESORB"):
        aux_types = (mode,)
    else:
        raise ValueError(f"orbit_type must be 'auto', 'POEORB', or 'RESORB' (got {orbit_type!r}).")

    cdir = Path(cache_dir).expanduser() if cache_dir is not None else (Path.home() / ".cache" / "sarlab" / "orbits")
    cdir.mkdir(parents=True, exist_ok=True)

    # 1. Cache-first lookup (prefer POEORB over RESORB, newest generation timestamp)
    for aux_t in aux_types:
        cached_hits: List[Tuple[float, Path]] = []
        for p in cdir.glob("*.EOF"):
            parsed = _parse_eof_validity(p.name)
            if parsed is None:
                continue
            pm, pa, gen_ts, vs, ve = parsed
            if pm == m_code and pa == aux_t and vs <= (t_s - pad) and ve >= (t_s + pad):
                cached_hits.append((gen_ts, p))
        if cached_hits:
            cached_hits.sort(key=lambda item: item[0], reverse=True)
            return cached_hits[0][1]

    errors: List[str] = []

    def _download_and_save(file_url: str, raw_name: str) -> Path:
        blob = _http_get_bytes(file_url, timeout_s=timeout_s)
        if raw_name.lower().endswith(".zip"):
            import io as _io

            with zipfile.ZipFile(_io.BytesIO(blob), "r") as zf:
                eof_member = next((n for n in zf.namelist() if n.upper().endswith(".EOF")), None)
                if eof_member is None:
                    raise ValueError(f"Orbit archive '{raw_name}' contains no .EOF entry.")
                eof_bytes = zf.read(eof_member)
                out_name = Path(eof_member).name
        else:
            eof_bytes = blob
            out_name = Path(raw_name).name

        # Validate XML before saving to cache
        parse_poeorb_eof(eof_bytes)
        out_path = cdir / out_name
        tmp_path = cdir / f".{out_name}.tmp"
        tmp_path.write_bytes(eof_bytes)
        tmp_path.replace(out_path)
        return out_path

    # 2. Remote lookup: ESA STEP mirror first, then NASA ASF fallback
    for aux_t in aux_types:
        # 2a. ESA STEP monthly index
        step_candidates: List[Tuple[float, str, str]] = []
        for yr, mo in _month_candidates(dt_utc):
            idx_url = f"https://step.esa.int/auxdata/orbits/Sentinel-1/{aux_t}/{m_code}/{yr:04d}/{mo:02d}/"
            try:
                html = _http_get_bytes(idx_url, timeout_s=timeout_s).decode("utf-8", errors="ignore")
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                errors.append(f"STEP {idx_url}: {exc}")
                continue
            for href in re.findall(r'href="([^"]+\.EOF(?:\.zip)?)"', html, flags=re.IGNORECASE):
                fname = href.rsplit("/", 1)[-1]
                parsed = _parse_eof_validity(fname)
                if parsed is None:
                    continue
                pm, pa, gen_ts, vs, ve = parsed
                if pm == m_code and pa == aux_t and vs <= (t_s - pad) and ve >= (t_s + pad):
                    full_url = href if href.startswith(("http://", "https://")) else (idx_url + fname)
                    step_candidates.append((gen_ts, full_url, fname))
        if step_candidates:
            step_candidates.sort(key=lambda item: item[0], reverse=True)
            _gen, best_url, best_name = step_candidates[0]
            try:
                return _download_and_save(best_url, best_name)
            except Exception as exc:
                errors.append(f"STEP download {best_url}: {exc}")

        # 2b. NASA ASF fallback mirror
        asf_dir = f"https://s1qc.asf.alaska.edu/aux_{aux_t.lower()}/"
        try:
            html = _http_get_bytes(asf_dir, timeout_s=timeout_s).decode("utf-8", errors="ignore")
            asf_candidates: List[Tuple[float, str, str]] = []
            for href in re.findall(r'href="([^"]+\.EOF(?:\.zip)?)"', html, flags=re.IGNORECASE):
                fname = href.rsplit("/", 1)[-1]
                parsed = _parse_eof_validity(fname)
                if parsed is None:
                    continue
                pm, pa, gen_ts, vs, ve = parsed
                if pm == m_code and pa == aux_t and vs <= (t_s - pad) and ve >= (t_s + pad):
                    full_url = href if href.startswith(("http://", "https://")) else (asf_dir + fname)
                    asf_candidates.append((gen_ts, full_url, fname))
            if asf_candidates:
                asf_candidates.sort(key=lambda item: item[0], reverse=True)
                _gen, best_url, best_name = asf_candidates[0]
                return _download_and_save(best_url, best_name)
        except Exception as exc:
            errors.append(f"ASF {asf_dir}: {exc}")

    detail = "; ".join(errors[-4:]) if errors else "no matching validity interval found"
    raise FileNotFoundError(
        f"No Sentinel-1 {m_code} {'/'.join(aux_types)} orbit file found covering {dt_utc.isoformat()} ({detail})."
    )


__all__ = [
    "compute_perpendicular_baseline",
    "fetch_s1_orbit",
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
