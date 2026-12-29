"""Clean-room Level-1 Sentinel-1 IW TOPS geometry, deramping & orbital back-geocoding.

Implements the published ESA / Miranda (2017) TOPS mathematical formulation purely in
NumPy/SciPy (Apache-2.0, zero Java, zero SNAP):
  - Full Sentinel-1 annotation XML parsing (bursts, Doppler centroid, FM rate, orbits, GCP grid)
  - WGS84 geodetic <-> ECEF transformations (Bowring iterative inverse)
  - Vectorized zero-Doppler Range-Doppler solver via Newton-Raphson + cubic Hermite PVA orbits
  - Exact Miranda (2017) TOPS deramp / reramp phase screens
  - Orbital Back-Geocoding & flat-Earth + topographic reference phase
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

from .orbit import _parse_utc, interpolate_orbit_hermite, interpolate_orbit_hermite_pva
from .types import OrbitStateVector, OrbitTrack, SPEED_OF_LIGHT_M_S

# WGS84 ellipsoid constants
WGS84_A = 6378137.0
WGS84_F = 1.0 / 298.257223563
WGS84_B = WGS84_A * (1.0 - WGS84_F)
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)
WGS84_EP2 = (WGS84_A * WGS84_A - WGS84_B * WGS84_B) / (WGS84_B * WGS84_B)


def _strip_tag(tag: str) -> str:
    return tag.split("}")[-1]


def _find_text(elem: ET.Element, tag: str, default: str = "") -> str:
    for node in elem.iter():
        if _strip_tag(node.tag) == tag and node.text is not None:
            return node.text.strip()
    return default


def _child_text(elem: ET.Element, tag: str, default: str = "") -> str:
    for child in elem:
        if _strip_tag(child.tag) == tag and child.text is not None:
            return child.text.strip()
    return default


def _parse_poly(raw: str) -> Tuple[float, ...]:
    vals = [float(tok) for tok in raw.replace("\n", " ").split() if tok.strip()]
    return tuple(vals)


@dataclass(frozen=True)
class S1BurstInfo:
    """Single Sentinel-1 TOPS burst timing and valid-sample mask."""

    index: int
    burst_id: Optional[int]
    azimuth_time_utc: str
    azimuth_time_s: float
    sensing_time_s: float
    byte_offset: int
    lines_per_burst: int
    samples_per_burst: int
    first_valid_sample: np.ndarray
    last_valid_sample: np.ndarray

    @property
    def first_valid_line(self) -> int:
        valid = np.flatnonzero(self.first_valid_sample >= 0)
        return int(valid[0]) if valid.size else 0

    @property
    def last_valid_line(self) -> int:
        valid = np.flatnonzero(self.last_valid_sample >= 0)
        return int(valid[-1]) if valid.size else self.lines_per_burst - 1

    def mid_azimuth_time_s(self, azimuth_time_interval_s: float) -> float:
        return self.azimuth_time_s + 0.5 * (self.lines_per_burst - 1) * float(azimuth_time_interval_s)


@dataclass(frozen=True)
class S1DopplerPoly:
    """Range-dependent Doppler centroid polynomial (Hz) at one azimuth epoch."""

    azimuth_time_s: float
    t0_s: float
    geometry_poly: Tuple[float, ...]
    data_poly: Tuple[float, ...]

    def eval_hz(self, tau_s: np.ndarray, *, use_data: bool = False) -> np.ndarray:
        coeffs = self.data_poly if (use_data and self.data_poly) else self.geometry_poly
        dt = np.asarray(tau_s, dtype=np.float64) - self.t0_s
        out = np.zeros_like(dt, dtype=np.float64)
        for p, c in enumerate(coeffs):
            out = out + c * (dt ** p)
        return out


@dataclass(frozen=True)
class S1FmRatePoly:
    """Range-dependent azimuth FM rate polynomial (Hz/s) at one azimuth epoch."""

    azimuth_time_s: float
    t0_s: float
    poly: Tuple[float, ...]

    def eval_hz_s(self, tau_s: np.ndarray) -> np.ndarray:
        dt = np.asarray(tau_s, dtype=np.float64) - self.t0_s
        out = np.zeros_like(dt, dtype=np.float64)
        for p, c in enumerate(self.poly):
            out = out + c * (dt ** p)
        return out


@dataclass(frozen=True)
class S1GeoGridPoint:
    """Official ESA geolocation grid tie point from Sentinel-1 annotation XML."""

    line: int
    pixel: int
    azimuth_time_s: float
    slant_range_time_s: float
    lat_deg: float
    lon_deg: float
    height_m: float
    incidence_deg: float


@dataclass
class S1TopsSwath:
    """Parsed Sentinel-1 IW TOPS subswath annotation & orbit geometry."""

    mission: str
    pass_direction: str
    subswath: str
    polarization: str
    radar_frequency_hz: float
    wavelength_m: float
    azimuth_steering_rate_deg_s: float
    azimuth_time_interval_s: float
    range_sampling_rate_hz: float
    range_pixel_spacing_m: float
    slant_range_time_s: float
    lines_per_burst: int
    samples_per_burst: int
    number_of_lines: int
    number_of_samples: int
    bursts: List[S1BurstInfo]
    dc_estimates: List[S1DopplerPoly]
    fm_rates: List[S1FmRatePoly]
    orbit: OrbitTrack
    gcp_grid: List[S1GeoGridPoint]

    def with_orbit(self, orbit: OrbitTrack) -> "S1TopsSwath":
        """Return a copy using an external precise orbit (e.g. AUX_POEORB .EOF)."""
        return replace(self, orbit=orbit)


def parse_s1_tops_xml(xml_source: Union[bytes, str, Path]) -> S1TopsSwath:
    """Parse a full ESA Sentinel-1A/B/C/D IW TOPS SLC annotation XML file."""
    if isinstance(xml_source, bytes):
        data = xml_source
    elif isinstance(xml_source, Path):
        data = xml_source.expanduser().read_bytes()
    else:
        raw = str(xml_source)
        if raw.lstrip().startswith("<"):
            data = raw.encode("utf-8")
        else:
            data = Path(raw).expanduser().read_bytes()

    try:
        root = ET.fromstring(data)
    except ET.ParseError as exc:
        raise ValueError(f"Invalid Sentinel-1 TOPS annotation XML: {exc}") from exc

    mission = _find_text(root, "missionId", "S1")
    pass_dir = _find_text(root, "pass", "DESCENDING").upper()
    subswath = _find_text(root, "swath", "IW1").upper()
    pol = _find_text(root, "polarisation", "VV").upper()

    freq_hz = float(_find_text(root, "radarFrequency", "5405000454.33435"))
    wavelength_m = SPEED_OF_LIGHT_M_S / freq_hz
    steering_deg_s = float(_find_text(root, "azimuthSteeringRate", "1.590368784"))
    az_dt = float(_find_text(root, "azimuthTimeInterval"))
    rg_fs = float(_find_text(root, "rangeSamplingRate"))
    rg_spacing = float(_find_text(root, "rangePixelSpacing"))
    slant_t0 = float(_find_text(root, "slantRangeTime"))
    lines_per_burst = int(_find_text(root, "linesPerBurst"))
    samples_per_burst = int(_find_text(root, "samplesPerBurst"))
    n_lines = int(_find_text(root, "numberOfLines", str(lines_per_burst)))
    n_samples = int(_find_text(root, "numberOfSamples", str(samples_per_burst)))

    # Parse bursts
    bursts: List[S1BurstInfo] = []
    for idx, b_el in enumerate(node for node in root.iter() if _strip_tag(node.tag) == "burst"):
        az_utc = _child_text(b_el, "azimuthTime")
        sens_utc = _child_text(b_el, "sensingTime") or az_utc
        az_iso, az_ts = _parse_utc(az_utc)
        _s_iso, sens_ts = _parse_utc(sens_utc)
        bid_txt = _child_text(b_el, "burstId")
        bid = int(bid_txt) if bid_txt.lstrip("-").isdigit() else None
        byte_off = int(_child_text(b_el, "byteOffset", "0") or 0)
        fvs_txt = _child_text(b_el, "firstValidSample")
        lvs_txt = _child_text(b_el, "lastValidSample")
        fvs = np.array([int(v) for v in fvs_txt.split()], dtype=np.int32) if fvs_txt else np.full(lines_per_burst, -1, dtype=np.int32)
        lvs = np.array([int(v) for v in lvs_txt.split()], dtype=np.int32) if lvs_txt else np.full(lines_per_burst, -1, dtype=np.int32)
        bursts.append(
            S1BurstInfo(
                index=idx,
                burst_id=bid,
                azimuth_time_utc=az_iso,
                azimuth_time_s=az_ts,
                sensing_time_s=sens_ts,
                byte_offset=byte_off,
                lines_per_burst=lines_per_burst,
                samples_per_burst=samples_per_burst,
                first_valid_sample=fvs,
                last_valid_sample=lvs,
            )
        )

    # Parse Doppler centroid polynomials
    dc_list: List[S1DopplerPoly] = []
    for d_el in (node for node in root.iter() if _strip_tag(node.tag) == "dcEstimate"):
        az_txt = _child_text(d_el, "azimuthTime")
        if not az_txt:
            continue
        _iso, az_ts = _parse_utc(az_txt)
        t0_s = float(_child_text(d_el, "t0", str(slant_t0)))
        geom_p = _parse_poly(_child_text(d_el, "geometryDcPolynomial"))
        data_p = _parse_poly(_child_text(d_el, "dataDcPolynomial"))
        dc_list.append(S1DopplerPoly(azimuth_time_s=az_ts, t0_s=t0_s, geometry_poly=geom_p, data_poly=data_p))
    dc_list.sort(key=lambda item: item.azimuth_time_s)

    # Parse azimuth FM rate polynomials (supports modern polynomial & legacy c0/c1/c2)
    fm_list: List[S1FmRatePoly] = []
    for f_el in (node for node in root.iter() if _strip_tag(node.tag) == "azimuthFmRate"):
        az_txt = _child_text(f_el, "azimuthTime")
        if not az_txt:
            continue
        _iso, az_ts = _parse_utc(az_txt)
        t0_s = float(_child_text(f_el, "t0", str(slant_t0)))
        poly_raw = _child_text(f_el, "azimuthFmRatePolynomial")
        if poly_raw:
            poly = _parse_poly(poly_raw)
        else:
            poly = (
                float(_child_text(f_el, "c0", "0")),
                float(_child_text(f_el, "c1", "0")),
                float(_child_text(f_el, "c2", "0")),
            )
        fm_list.append(S1FmRatePoly(azimuth_time_s=az_ts, t0_s=t0_s, poly=poly))
    fm_list.sort(key=lambda item: item.azimuth_time_s)

    # Parse embedded orbit state vectors
    osvs: List[OrbitStateVector] = []
    for o_el in (node for node in root.iter() if _strip_tag(node.tag) == "orbit"):
        t_txt = _child_text(o_el, "time")
        if not t_txt:
            continue
        utc_iso, ts = _parse_utc(t_txt)
        pos_el = next((c for c in o_el if _strip_tag(c.tag) == "position"), None)
        vel_el = next((c for c in o_el if _strip_tag(c.tag) == "velocity"), None)
        if pos_el is None or vel_el is None:
            continue
        osvs.append(
            OrbitStateVector(
                utc_iso=utc_iso,
                timestamp_s=ts,
                x=float(_child_text(pos_el, "x")),
                y=float(_child_text(pos_el, "y")),
                z=float(_child_text(pos_el, "z")),
                vx=float(_child_text(vel_el, "x")),
                vy=float(_child_text(vel_el, "y")),
                vz=float(_child_text(vel_el, "z")),
            )
        )
    osvs.sort(key=lambda v: v.timestamp_s)
    if len(osvs) < 2:
        raise ValueError("Sentinel-1 annotation XML contains fewer than 2 orbit state vectors.")
    orbit = OrbitTrack(mission=mission, reference_utc=osvs[0].utc_iso, vectors=osvs)

    # Parse official ESA geolocation grid points
    gcp_grid: List[S1GeoGridPoint] = []
    for g_el in (node for node in root.iter() if _strip_tag(node.tag) == "geolocationGridPoint"):
        az_txt = _child_text(g_el, "azimuthTime")
        if not az_txt:
            continue
        _iso, az_ts = _parse_utc(az_txt)
        gcp_grid.append(
            S1GeoGridPoint(
                line=int(_child_text(g_el, "line", "0")),
                pixel=int(_child_text(g_el, "pixel", "0")),
                azimuth_time_s=az_ts,
                slant_range_time_s=float(_child_text(g_el, "slantRangeTime", "0")),
                lat_deg=float(_child_text(g_el, "latitude", "0")),
                lon_deg=float(_child_text(g_el, "longitude", "0")),
                height_m=float(_child_text(g_el, "height", "0")),
                incidence_deg=float(_child_text(g_el, "incidenceAngle", "0")),
            )
        )

    return S1TopsSwath(
        mission=mission,
        pass_direction=pass_dir,
        subswath=subswath,
        polarization=pol,
        radar_frequency_hz=freq_hz,
        wavelength_m=wavelength_m,
        azimuth_steering_rate_deg_s=steering_deg_s,
        azimuth_time_interval_s=az_dt,
        range_sampling_rate_hz=rg_fs,
        range_pixel_spacing_m=rg_spacing,
        slant_range_time_s=slant_t0,
        lines_per_burst=lines_per_burst,
        samples_per_burst=samples_per_burst,
        number_of_lines=n_lines,
        number_of_samples=n_samples,
        bursts=bursts,
        dc_estimates=dc_list,
        fm_rates=fm_list,
        orbit=orbit,
        gcp_grid=gcp_grid,
    )


def llh_to_ecef(
    lon_deg: Union[float, np.ndarray],
    lat_deg: Union[float, np.ndarray],
    height_m: Union[float, np.ndarray] = 0.0,
) -> np.ndarray:
    """Convert WGS84 geodetic (lon deg, lat deg, ellipsoid height m) to ECEF XYZ (m)."""
    lon = np.deg2rad(np.asarray(lon_deg, dtype=np.float64))
    lat = np.deg2rad(np.asarray(lat_deg, dtype=np.float64))
    h = np.asarray(height_m, dtype=np.float64)
    lon_b, lat_b, h_b = np.broadcast_arrays(lon, lat, h)

    sin_lat = np.sin(lat_b)
    cos_lat = np.cos(lat_b)
    n_curv = WGS84_A / np.sqrt(1.0 - WGS84_E2 * sin_lat * sin_lat)

    x = (n_curv + h_b) * cos_lat * np.cos(lon_b)
    y = (n_curv + h_b) * cos_lat * np.sin(lon_b)
    z = (n_curv * (1.0 - WGS84_E2) + h_b) * sin_lat
    return np.stack([x, y, z], axis=-1)


def ecef_to_llh(ecef_xyz: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert ECEF XYZ (m, shape ``(..., 3)``) to WGS84 (lon deg, lat deg, height m)."""
    xyz = np.asarray(ecef_xyz, dtype=np.float64)
    x = xyz[..., 0]
    y = xyz[..., 1]
    z = xyz[..., 2]

    p = np.hypot(x, y)
    lon = np.arctan2(y, x)
    theta = np.arctan2(z * WGS84_A, np.maximum(p * WGS84_B, 1e-12))
    sin_t = np.sin(theta)
    cos_t = np.cos(theta)
    lat = np.arctan2(
        z + WGS84_EP2 * WGS84_B * (sin_t ** 3),
        p - WGS84_E2 * WGS84_A * (cos_t ** 3),
    )
    # 2 Bowring refinements for < 0.1 mm accuracy globally
    for _ in range(2):
        sin_l = np.sin(lat)
        n_curv = WGS84_A / np.sqrt(1.0 - WGS84_E2 * sin_l * sin_l)
        h = np.where(np.abs(np.cos(lat)) > 1e-6, p / np.cos(lat) - n_curv, np.abs(z) - WGS84_B)
        lat = np.arctan2(z, np.maximum(p * (1.0 - WGS84_E2 * n_curv / np.maximum(n_curv + h, 1e-12)), 1e-12))
        lat = np.where(p < 1e-6, np.sign(z) * (math.pi / 2.0), lat)

    sin_l = np.sin(lat)
    n_curv = WGS84_A / np.sqrt(1.0 - WGS84_E2 * sin_l * sin_l)
    height = np.where(np.abs(np.cos(lat)) > 1e-6, p / np.cos(lat) - n_curv, np.abs(z) - WGS84_B)
    return np.rad2deg(lon), np.rad2deg(lat), height


def geo_to_radar(
    swath: S1TopsSwath,
    lon_deg: Union[float, np.ndarray],
    lat_deg: Union[float, np.ndarray],
    height_m: Union[float, np.ndarray] = 0.0,
    *,
    orbit: Optional[OrbitTrack] = None,
    burst_idx: Optional[int] = None,
    max_iter: int = 10,
    tol_s: float = 1e-9,
) -> Dict[str, np.ndarray]:
    """Vectorized zero-Doppler Range-Doppler solver mapping WGS84 targets to radar coords."""
    orb = orbit if orbit is not None else swath.orbit
    t_orb = orb.times_s
    t_min, t_max = float(t_orb[0]), float(t_orb[-1])

    lon_arr, lat_arr, h_arr = np.broadcast_arrays(
        np.asarray(lon_deg, dtype=np.float64),
        np.asarray(lat_deg, dtype=np.float64),
        np.asarray(height_m, dtype=np.float64),
    )
    out_shape = lon_arr.shape
    p_tgt = llh_to_ecef(lon_arr, lat_arr, h_arr).reshape(-1, 3)
    n_pts = p_tgt.shape[0]
    valid = np.all(np.isfinite(p_tgt), axis=1)

    if burst_idx is not None:
        eta0_guess = swath.bursts[burst_idx].mid_azimuth_time_s(swath.azimuth_time_interval_s)
    elif swath.bursts:
        eta0_guess = 0.5 * (
            swath.bursts[0].azimuth_time_s
            + swath.bursts[-1].azimuth_time_s
            + (swath.lines_per_burst - 1) * swath.azimuth_time_interval_s
        )
    else:
        eta0_guess = 0.5 * (t_min + t_max)

    eta = np.full(n_pts, float(np.clip(eta0_guess, t_min, t_max)), dtype=np.float64)
    p_safe = np.where(valid[:, None], p_tgt, llh_to_ecef(0.0, 0.0, 0.0)[None, :])

    pos = np.zeros_like(p_safe)
    vel = np.zeros_like(p_safe)
    for _ in range(max(1, int(max_iter))):
        pos, vel, acc = interpolate_orbit_hermite_pva(orb, eta)
        diff = pos - p_safe
        f = np.sum(diff * vel, axis=1)
        fp = np.sum(vel * vel, axis=1) + np.sum(diff * acc, axis=1)
        step = np.where(np.abs(fp) > 1e-6, f / np.where(np.abs(fp) > 1e-6, fp, 1.0), 0.0)
        eta_next = np.clip(eta - step, t_min, t_max)
        max_step = float(np.max(np.abs(eta_next[valid] - eta[valid]))) if np.any(valid) else 0.0
        eta = eta_next
        if max_step < float(tol_s):
            break

    pos, _vel, _acc = interpolate_orbit_hermite_pva(orb, eta)
    los = pos - p_safe
    slant_range_m = np.linalg.norm(los, axis=1)
    slant_range_time_s = 2.0 * slant_range_m / SPEED_OF_LIGHT_M_S
    sample = (slant_range_time_s - swath.slant_range_time_s) * swath.range_sampling_rate_hz

    # Ellipsoidal surface normal for incidence angle
    lon_r = np.deg2rad(lon_arr.ravel())
    lat_r = np.deg2rad(lat_arr.ravel())
    normal = np.stack(
        [np.cos(lat_r) * np.cos(lon_r), np.cos(lat_r) * np.sin(lon_r), np.sin(lat_r)],
        axis=1,
    )
    los_hat = los / np.maximum(slant_range_m[:, None], 1e-6)
    cos_inc = np.clip(np.sum(los_hat * normal, axis=1), -1.0, 1.0)
    incidence_deg = np.rad2deg(np.arccos(cos_inc))

    if swath.bursts:
        if burst_idx is not None:
            b = swath.bursts[burst_idx]
            line_in_burst = (eta - b.azimuth_time_s) / swath.azimuth_time_interval_s
            line = float(burst_idx * swath.lines_per_burst) + line_in_burst
        else:
            b_mids = np.array([b.mid_azimuth_time_s(swath.azimuth_time_interval_s) for b in swath.bursts], dtype=np.float64)
            b_starts = np.array([b.azimuth_time_s for b in swath.bursts], dtype=np.float64)
            nearest = np.argmin(np.abs(eta[:, None] - b_mids[None, :]), axis=1)
            line_in_burst = (eta - b_starts[nearest]) / swath.azimuth_time_interval_s
            line = nearest.astype(np.float64) * float(swath.lines_per_burst) + line_in_burst
    else:
        line_in_burst = np.zeros(n_pts, dtype=np.float64)
        line = np.zeros(n_pts, dtype=np.float64)

    out_map = {
        "azimuth_time_s": eta,
        "slant_range_m": slant_range_m,
        "slant_range_time_s": slant_range_time_s,
        "line": line,
        "line_in_burst": line_in_burst,
        "sample": sample,
        "incidence_deg": incidence_deg,
    }
    for key, arr in out_map.items():
        arr = np.where(valid, arr, np.nan)
        out_map[key] = arr.reshape(out_shape)
    return out_map


def _nearest_fm_rate(swath: S1TopsSwath, eta_s: float) -> S1FmRatePoly:
    return min(swath.fm_rates, key=lambda item: abs(item.azimuth_time_s - eta_s))


def _nearest_dc_poly(swath: S1TopsSwath, eta_s: float) -> S1DopplerPoly:
    return min(swath.dc_estimates, key=lambda item: abs(item.azimuth_time_s - eta_s))


def compute_tops_deramp_phase(
    swath: S1TopsSwath,
    burst_idx: int,
    lines: Optional[np.ndarray] = None,
    samples: Optional[np.ndarray] = None,
    *,
    include_dc: bool = False,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Compute exact Miranda (2017) Sentinel-1 TOPS deramp phase screen (radians).

    Returns ``(phi_deramp, params)`` where:
      - ``deramp_burst(z, phi) = z * exp(-1j * phi)``
      - ``reramp_burst(z, phi) = z * exp(+1j * phi)``
    """
    b = swath.bursts[burst_idx]
    eta_mid = b.mid_azimuth_time_s(swath.azimuth_time_interval_s)
    _pos, vel = interpolate_orbit_hermite(swath.orbit, np.array([eta_mid]))
    v_s = float(np.linalg.norm(vel[0]))

    k_psi_rad_s = math.radians(swath.azimuth_steering_rate_deg_s)
    k_s = (2.0 * v_s / swath.wavelength_m) * k_psi_rad_s

    ln = (
        np.arange(b.lines_per_burst, dtype=np.float64)[:, None]
        if lines is None
        else np.asarray(lines, dtype=np.float64)
    )
    sp = (
        np.arange(b.samples_per_burst, dtype=np.float64)[None, :]
        if samples is None
        else np.asarray(samples, dtype=np.float64)
    )
    eta = b.azimuth_time_s + ln * swath.azimuth_time_interval_s
    tau = swath.slant_range_time_s + sp / swath.range_sampling_rate_hz

    fm_poly = _nearest_fm_rate(swath, eta_mid)
    k_a = fm_poly.eval_hz_s(tau)
    # Preserve native negative sign of S1 azimuthFmRatePolynomial (Miranda 2017 eq. 2)
    denom = k_a - k_s
    k_t = (k_a * k_s) / np.where(np.abs(denom) > 1e-6, denom, -1.0)

    dc_poly = _nearest_dc_poly(swath, eta_mid)
    f_dc = dc_poly.eval_hz(tau, use_data=False)
    eta_ref = eta_mid - f_dc / np.where(np.abs(k_a) > 1e-6, k_a, -1.0)
    d_eta = eta - eta_ref
    phi = math.pi * k_t * (d_eta ** 2)
    if include_dc:
        phi = phi + 2.0 * math.pi * f_dc * (eta - eta_mid)

    params = {
        "v_sat_m_s": round(v_s, 3),
        "k_s_hz_s": round(float(k_s), 3),
        "k_a_mid_hz_s": round(float(np.mean(k_a)), 3),
        "k_t_mid_hz_s": round(float(np.mean(k_t)), 3),
        "f_dc_mid_hz": round(float(np.mean(f_dc)), 3),
        "eta_mid_s": float(eta_mid),
    }
    return phi, params


def deramp_burst(slc_burst: np.ndarray, deramp_phase_rad: np.ndarray) -> np.ndarray:
    """Remove TOPS azimuth steering chirp prior to resampling."""
    return np.asarray(slc_burst, dtype=np.complex128) * np.exp(-1j * np.asarray(deramp_phase_rad, dtype=np.float64))


def reramp_burst(deramped_burst: np.ndarray, deramp_phase_rad: np.ndarray) -> np.ndarray:
    """Restore TOPS azimuth steering chirp after resampling."""
    return np.asarray(deramped_burst, dtype=np.complex128) * np.exp(1j * np.asarray(deramp_phase_rad, dtype=np.float64))


def tops_backgeocode(
    primary: S1TopsSwath,
    secondary: S1TopsSwath,
    lon_deg: np.ndarray,
    lat_deg: np.ndarray,
    height_m: np.ndarray,
    *,
    primary_burst: Optional[int] = None,
    secondary_burst: Optional[int] = None,
) -> Dict[str, np.ndarray]:
    """Orbital Back-Geocoding mapping a DEM grid into both primary and secondary bursts."""
    pri = geo_to_radar(primary, lon_deg, lat_deg, height_m, burst_idx=primary_burst)
    sec = geo_to_radar(secondary, lon_deg, lat_deg, height_m, burst_idx=secondary_burst)
    r_diff = sec["slant_range_m"] - pri["slant_range_m"]
    topo_phase = -(4.0 * math.pi / primary.wavelength_m) * r_diff
    topo_wrapped = np.angle(np.exp(1j * np.nan_to_num(topo_phase, nan=0.0)))
    topo_wrapped[~np.isfinite(topo_phase)] = np.nan
    return {
        "primary_line": pri["line"],
        "primary_line_in_burst": pri["line_in_burst"],
        "primary_sample": pri["sample"],
        "secondary_line": sec["line"],
        "secondary_line_in_burst": sec["line_in_burst"],
        "secondary_sample": sec["sample"],
        "delta_line": sec["line"] - pri["line"],
        "delta_sample": sec["sample"] - pri["sample"],
        "slant_range_diff_m": r_diff,
        "topo_phase_rad": topo_phase,
        "topo_phase_wrapped_rad": topo_wrapped,
        "incidence_deg": pri["incidence_deg"],
    }


__all__ = [
    "S1BurstInfo",
    "S1DopplerPoly",
    "S1FmRatePoly",
    "S1GeoGridPoint",
    "S1TopsSwath",
    "WGS84_A",
    "WGS84_B",
    "WGS84_E2",
    "WGS84_F",
    "compute_tops_deramp_phase",
    "deramp_burst",
    "ecef_to_llh",
    "geo_to_radar",
    "llh_to_ecef",
    "parse_s1_tops_xml",
    "reramp_burst",
    "tops_backgeocode",
]
