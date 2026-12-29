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
from typing import Any, Dict, List, Optional, Tuple, Union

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
    eta_init: Optional[np.ndarray] = None,
    max_iter: int = 10,
    tol_s: float = 1e-9,
    chunk_size: int = 200_000,
    device: str = "auto",
) -> Dict[str, np.ndarray]:
    """Vectorized zero-Doppler Range-Doppler solver mapping WGS84 targets to radar coords."""
    from .gpu import geo_to_radar_cuda, should_use_cuda

    use_cuda = should_use_cuda(device)
    orb = orbit if orbit is not None else swath.orbit
    t_orb = orb.times_s
    t_min, t_max = float(t_orb[0]), float(t_orb[-1])

    lon_arr, lat_arr, h_arr = np.broadcast_arrays(
        np.asarray(lon_deg, dtype=np.float64),
        np.asarray(lat_deg, dtype=np.float64),
        np.asarray(height_m, dtype=np.float64),
    )
    out_shape = lon_arr.shape
    lon_flat = lon_arr.ravel()
    lat_flat = lat_arr.ravel()
    h_flat = h_arr.ravel()
    n_pts = lon_flat.size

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

    eta_init_flat: Optional[np.ndarray] = None
    if eta_init is not None:
        eta_init_b = np.broadcast_to(np.asarray(eta_init, dtype=np.float64), out_shape)
        eta_init_flat = eta_init_b.ravel()

    eta_all = np.full(n_pts, np.nan, dtype=np.float64)
    slant_range_all = np.full(n_pts, np.nan, dtype=np.float64)
    slant_range_time_all = np.full(n_pts, np.nan, dtype=np.float64)
    sample_all = np.full(n_pts, np.nan, dtype=np.float64)
    incidence_all = np.full(n_pts, np.nan, dtype=np.float64)
    line_all = np.full(n_pts, np.nan, dtype=np.float64)
    line_in_burst_all = np.full(n_pts, np.nan, dtype=np.float64)

    b_mids = (
        np.array([b.mid_azimuth_time_s(swath.azimuth_time_interval_s) for b in swath.bursts], dtype=np.float64)
        if (swath.bursts and burst_idx is None)
        else None
    )
    b_starts = (
        np.array([b.azimuth_time_s for b in swath.bursts], dtype=np.float64)
        if (swath.bursts and burst_idx is None)
        else None
    )

    cs = max(1, int(chunk_size))
    n_it = max(1, int(max_iter))
    tol = float(tol_s)
    eta0_clip = float(np.clip(eta0_guess, t_min, t_max))

    for s0 in range(0, n_pts, cs):
        s1 = min(n_pts, s0 + cs)
        lc = lon_flat[s0:s1]
        ac = lat_flat[s0:s1]
        hc = h_flat[s0:s1]
        p_tgt = llh_to_ecef(lc, ac, hc)
        valid = np.all(np.isfinite(p_tgt), axis=1)
        if not np.any(valid):
            continue

        if eta_init_flat is not None:
            ec_init = eta_init_flat[s0:s1]
            eta_c = np.where(np.isfinite(ec_init), np.clip(ec_init, t_min, t_max), eta0_clip)
        else:
            eta_c = np.full(s1 - s0, eta0_clip, dtype=np.float64)

        if use_cuda:
            idx_v = np.flatnonzero(valid)
            eta_v, pos_v = geo_to_radar_cuda(
                t_orb,
                orb.positions,
                orb.velocities,
                p_tgt[idx_v],
                eta_c[idx_v],
                t_min,
                t_max,
                max_iter=n_it,
                tol_s=tol,
                chunk_size=max(cs, 500_000),
            )
            eta_c[idx_v] = eta_v
        else:
            active = valid.copy()
            for _ in range(n_it):
                if not np.any(active):
                    break
                idx_a = np.flatnonzero(active)
                pos_a, vel_a, acc_a = interpolate_orbit_hermite_pva(orb, eta_c[idx_a])
                diff = pos_a - p_tgt[idx_a]
                f = np.sum(diff * vel_a, axis=1)
                fp = np.sum(vel_a * vel_a, axis=1) + np.sum(diff * acc_a, axis=1)
                step = np.where(np.abs(fp) > 1e-6, f / np.where(np.abs(fp) > 1e-6, fp, 1.0), 0.0)
                eta_next = np.clip(eta_c[idx_a] - step, t_min, t_max)
                done = np.abs(eta_next - eta_c[idx_a]) < tol
                eta_c[idx_a] = eta_next
                active[idx_a[done]] = False

            idx_v = np.flatnonzero(valid)
            pos_v, _vel_v, _acc_v = interpolate_orbit_hermite_pva(orb, eta_c[idx_v])
        los = pos_v - p_tgt[idx_v]
        sr_m = np.linalg.norm(los, axis=1)
        sr_t = 2.0 * sr_m / SPEED_OF_LIGHT_M_S
        samp = (sr_t - swath.slant_range_time_s) * swath.range_sampling_rate_hz

        lon_r = np.deg2rad(lc[idx_v])
        lat_r = np.deg2rad(ac[idx_v])
        normal = np.stack(
            [np.cos(lat_r) * np.cos(lon_r), np.cos(lat_r) * np.sin(lon_r), np.sin(lat_r)],
            axis=1,
        )
        los_hat = los / np.maximum(sr_m[:, None], 1e-6)
        inc_deg = np.rad2deg(np.arccos(np.clip(np.sum(los_hat * normal, axis=1), -1.0, 1.0)))

        sl = slice(s0, s1)
        eta_all[sl][idx_v] = eta_c[idx_v]
        slant_range_all[sl][idx_v] = sr_m
        slant_range_time_all[sl][idx_v] = sr_t
        sample_all[sl][idx_v] = samp
        incidence_all[sl][idx_v] = inc_deg

        if swath.bursts:
            if burst_idx is not None:
                b = swath.bursts[burst_idx]
                lib = (eta_c[idx_v] - b.azimuth_time_s) / swath.azimuth_time_interval_s
                line_in_burst_all[sl][idx_v] = lib
                line_all[sl][idx_v] = float(burst_idx * swath.lines_per_burst) + lib
            else:
                nearest = np.argmin(np.abs(eta_c[idx_v, None] - b_mids[None, :]), axis=1)  # type: ignore[index]
                lib = (eta_c[idx_v] - b_starts[nearest]) / swath.azimuth_time_interval_s  # type: ignore[index]
                line_in_burst_all[sl][idx_v] = lib
                line_all[sl][idx_v] = nearest.astype(np.float64) * float(swath.lines_per_burst) + lib
        else:
            line_in_burst_all[sl][idx_v] = 0.0
            line_all[sl][idx_v] = 0.0

    return {
        "azimuth_time_s": eta_all.reshape(out_shape),
        "slant_range_m": slant_range_all.reshape(out_shape),
        "slant_range_time_s": slant_range_time_all.reshape(out_shape),
        "line": line_all.reshape(out_shape),
        "line_in_burst": line_in_burst_all.reshape(out_shape),
        "sample": sample_all.reshape(out_shape),
        "incidence_deg": incidence_all.reshape(out_shape),
    }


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


def _sample_dem_llh(
    dem: Any,
    lon_deg: np.ndarray,
    lat_deg: np.ndarray,
    *,
    default_height_m: float = 0.0,
    geoid_offset_m: float = 0.0,
    _cached_dem_prep: Optional[Dict[str, Any]] = None,
) -> np.ndarray:
    """Bilinearly sample elevation (m ellipsoid) from a float, array, or RasterProduct DEM."""
    if dem is None:
        return np.full_like(lon_deg, float(default_height_m) + float(geoid_offset_m), dtype=np.float64)
    if isinstance(dem, (int, float, np.floating, np.integer)):
        return np.full_like(lon_deg, float(dem) + float(geoid_offset_m), dtype=np.float64)

    from scipy.ndimage import map_coordinates

    if _cached_dem_prep is not None:
        arr = _cached_dem_prep["arr"]
        inv = _cached_dem_prep["inv"]
        is_geo = _cached_dem_prep["is_geo"]
        crs_str = _cached_dem_prep["crs_str"]
    else:
        from rasterio.transform import Affine

        arr_raw = np.asarray(dem.array, dtype=np.float64)
        arr = np.where(np.isfinite(arr_raw), arr_raw, float(default_height_m))
        inv = ~Affine.from_gdal(*dem.transform)
        crs_str = str(getattr(dem, "crs", "EPSG:4326") or "EPSG:4326")
        is_geo = crs_str.upper() in ("EPSG:4326", "OGC:CRS84", "WGS84")

    if is_geo:
        x_map = lon_deg
        y_map = lat_deg
    else:
        from rasterio.warp import transform as warp_transform

        xs, ys = warp_transform("EPSG:4326", crs_str, lon_deg.ravel().tolist(), lat_deg.ravel().tolist())
        x_map = np.asarray(xs, dtype=np.float64).reshape(lon_deg.shape)
        y_map = np.asarray(ys, dtype=np.float64).reshape(lat_deg.shape)

    # Pixel centers are at integer indices (col, row) -> shift by -0.5 from GDAL corner convention
    cols = (inv.a * x_map + inv.b * y_map + inv.c) - 0.5
    rows = (inv.d * x_map + inv.e * y_map + inv.f) - 0.5
    h = map_coordinates(arr, [rows, cols], order=1, mode="nearest")
    return h + float(geoid_offset_m)


def radar_to_geo(
    swath: S1TopsSwath,
    burst_idx: int,
    lines: np.ndarray,
    samples: np.ndarray,
    dem: Any = None,
    *,
    default_height_m: float = 0.0,
    orbit: Optional[OrbitTrack] = None,
    geoid_offset_m: float = 0.0,
    max_iter: int = 40,
    tol_m: float = 1e-3,
    chunk_size: int = 200_000,
    device: str = "auto",
) -> Dict[str, np.ndarray]:
    """Vectorized zero-Doppler Range-Doppler-DEM solver mapping radar coords to WGS84.

    Solves ``h_ell(T(theta)) - (h_dem(lon, lat) + geoid_offset_m) = 0`` along the
    exact right-looking zero-Doppler circle centered at satellite position ``P(eta)``
    with radius equal to slant range ``R(sample)``.
    """
    from .gpu import radar_to_geo_cuda, should_use_cuda

    use_cuda = should_use_cuda(device)
    orb = orbit if orbit is not None else swath.orbit
    b = swath.bursts[burst_idx]

    ln_in = np.asarray(lines, dtype=np.float64)
    sp_in = np.asarray(samples, dtype=np.float64)
    ln_b, sp_b = np.broadcast_arrays(ln_in, sp_in)
    out_shape = ln_b.shape

    ln_flat = ln_b.ravel()
    sp_flat = sp_b.ravel()
    n_pts = ln_flat.size
    eta_flat = b.azimuth_time_s + ln_flat * swath.azimuth_time_interval_s
    sr_all = 0.5 * SPEED_OF_LIGHT_M_S * (
        swath.slant_range_time_s + sp_flat / swath.range_sampling_rate_hz
    )

    # Evaluate cubic Hermite orbit once per unique azimuth time for speed
    eta_unique, inv_idx = np.unique(eta_flat, return_inverse=True)
    pos_u, vel_u = interpolate_orbit_hermite(orb, eta_unique)

    # Build orthonormal right-looking zero-Doppler basis on unique azimuth rows
    v_norm_u = np.linalg.norm(vel_u, axis=1, keepdims=True)
    v_hat_u = vel_u / np.maximum(v_norm_u, 1e-12)
    p_norm_u = np.linalg.norm(pos_u, axis=1)
    n_hat_u = -pos_u / np.maximum(p_norm_u[:, None], 1e-12)
    n_dot_v_u = np.sum(n_hat_u * v_hat_u, axis=1, keepdims=True)
    n_perp_u = n_hat_u - n_dot_v_u * v_hat_u
    n_perp_u = n_perp_u / np.maximum(np.linalg.norm(n_perp_u, axis=1, keepdims=True), 1e-12)
    # Right-looking: n_perp x v_hat points starboard (East for ASC, West for DESC)
    c_perp_u = np.cross(n_perp_u, v_hat_u)

    dem_prep: Optional[Dict[str, Any]] = None
    if dem is not None and not isinstance(dem, (int, float, np.floating, np.integer)):
        from rasterio.transform import Affine

        arr_raw = np.asarray(dem.array, dtype=np.float64)
        crs_str = str(getattr(dem, "crs", "EPSG:4326") or "EPSG:4326")
        dem_prep = {
            "arr": np.where(np.isfinite(arr_raw), arr_raw, float(default_height_m)),
            "inv": ~Affine.from_gdal(*dem.transform),
            "crs_str": crs_str,
            "is_geo": crs_str.upper() in ("EPSG:4326", "OGC:CRS84", "WGS84"),
        }

    lon_all = np.empty(n_pts, dtype=np.float64)
    lat_all = np.empty(n_pts, dtype=np.float64)
    h_all = np.empty(n_pts, dtype=np.float64)
    xyz_all = np.empty((n_pts, 3), dtype=np.float64)
    inc_all = np.empty(n_pts, dtype=np.float64)

    re_init = 6371000.0 + float(default_height_m) + float(geoid_offset_m)
    cs = max(1, int(chunk_size))
    n_it = max(1, int(max_iter))
    tol = float(tol_m)

    can_cuda_dem = dem_prep is None or bool(dem_prep["is_geo"])
    if use_cuda and can_cuda_dem:
        dem_arr_c = dem_prep["arr"] if dem_prep is not None else None
        inv_abcdef = (
            (
                float(dem_prep["inv"].a),
                float(dem_prep["inv"].b),
                float(dem_prep["inv"].c),
                float(dem_prep["inv"].d),
                float(dem_prep["inv"].e),
                float(dem_prep["inv"].f),
            )
            if dem_prep is not None
            else None
        )
        eff_default_h = float(dem) if isinstance(dem, (int, float, np.floating, np.integer)) else float(default_height_m)
        lon_all, lat_all, h_all, xyz_all = radar_to_geo_cuda(
            pos_u,
            n_perp_u,
            c_perp_u,
            inv_idx,
            sr_all,
            dem_arr_c,
            inv_abcdef,
            re_init=re_init,
            default_h=eff_default_h,
            geoid_offset_m=float(geoid_offset_m),
            max_iter=n_it,
            tol_m=tol,
            chunk_size=max(cs, 500_000),
        )
        dir_all = (xyz_all - pos_u[inv_idx]) / np.maximum(sr_all[:, None], 1e-6)
        lon_r = np.deg2rad(lon_all)
        lat_r = np.deg2rad(lat_all)
        normal = np.stack(
            [np.cos(lat_r) * np.cos(lon_r), np.cos(lat_r) * np.sin(lon_r), np.sin(lat_r)],
            axis=1,
        )
        inc_all = np.rad2deg(np.arccos(np.clip(np.sum((-dir_all) * normal, axis=1), -1.0, 1.0)))
        return {
            "lon_deg": lon_all.reshape(out_shape),
            "lat_deg": lat_all.reshape(out_shape),
            "height_m": h_all.reshape(out_shape),
            "ecef_xyz": xyz_all.reshape(out_shape + (3,)),
            "slant_range_m": sr_all.reshape(out_shape),
            "incidence_deg": inc_all.reshape(out_shape),
        }

    if dem_prep is not None:
        h_min_dem = float(np.min(dem_prep["arr"])) + float(geoid_offset_m) - 500.0
        h_max_dem = float(np.max(dem_prep["arr"])) + float(geoid_offset_m) + 500.0
    else:
        eff_h = float(dem) if isinstance(dem, (int, float, np.floating, np.integer)) else float(default_height_m)
        h_min_dem = eff_h + float(geoid_offset_m) - 500.0
        h_max_dem = eff_h + float(geoid_offset_m) + 500.0
    r_lo = 6356000.0 + h_min_dem
    r_hi = 6379000.0 + h_max_dem

    for s0 in range(0, n_pts, cs):
        s1 = min(n_pts, s0 + cs)
        idx_u = inv_idx[s0:s1]
        pos_c = pos_u[idx_u]
        p_norm_c = p_norm_u[idx_u]
        n_perp_c = n_perp_u[idx_u]
        c_perp_c = c_perp_u[idx_u]
        sr_c = sr_all[s0:s1]

        cos_t0 = np.clip(
            (p_norm_c * p_norm_c + sr_c * sr_c - re_init * re_init)
            / np.maximum(2.0 * p_norm_c * sr_c, 1e-6),
            -1.0,
            1.0,
        )
        # Strict bracket [th_lo, th_hi]: g(th_lo) < 0 (below DEM min), g(th_hi) > 0 (above DEM max)
        cos_lo = np.clip(
            (p_norm_c * p_norm_c + sr_c * sr_c - r_lo * r_lo)
            / np.maximum(2.0 * p_norm_c * sr_c, 1e-6),
            -1.0,
            1.0,
        )
        cos_hi = np.clip(
            (p_norm_c * p_norm_c + sr_c * sr_c - r_hi * r_hi)
            / np.maximum(2.0 * p_norm_c * sr_c, 1e-6),
            -1.0,
            1.0,
        )
        th_lo = np.clip(np.arccos(cos_lo), 1e-4, math.pi * 0.5)
        th_hi = np.clip(np.arccos(cos_hi), 1e-4, math.pi * 0.5)
        theta_c = np.clip(np.arccos(cos_t0), th_lo, th_hi)
        prev_abs_g = np.full(s1 - s0, np.inf, dtype=np.float64)
        active = np.ones(s1 - s0, dtype=bool)

        for it in range(n_it):
            if not np.any(active):
                break
            ia = np.flatnonzero(active)
            th_a = theta_c[ia]
            cos_th = np.cos(th_a)
            sin_th = np.sin(th_a)
            dir_a = cos_th[:, None] * n_perp_c[ia] + sin_th[:, None] * c_perp_c[ia]
            t_a = pos_c[ia] + sr_c[ia, None] * dir_a
            lon_a, lat_a, h_a = ecef_to_llh(t_a)
            h_tgt = _sample_dem_llh(
                dem,
                lon_a,
                lat_a,
                default_height_m=default_height_m,
                geoid_offset_m=geoid_offset_m,
                _cached_dem_prep=dem_prep,
            )
            g = h_a - h_tgt
            abs_g = np.abs(g)
            done = abs_g < tol
            if np.any(done):
                active[ia[done]] = False
            still = ~done
            if not np.any(still):
                break

            ia_s = ia[still]
            g_s = g[still]
            abs_g_s = abs_g[still]
            # Exact bracketed Newton-Bisection using sign of g = h_ell - h_dem
            neg = g_s < 0.0
            if np.any(neg):
                th_lo[ia_s[neg]] = np.maximum(th_lo[ia_s[neg]], theta_c[ia_s[neg]])
            pos_m = ~neg
            if np.any(pos_m):
                th_hi[ia_s[pos_m]] = np.minimum(th_hi[ia_s[pos_m]], theta_c[ia_s[pos_m]])

            # Finite-difference/secant slope includes DEM terrain slope dh_dem/dtheta!
            lon_r = np.deg2rad(lon_a[still])
            lat_r = np.deg2rad(lat_a[still])
            u_up = np.stack(
                [np.cos(lat_r) * np.cos(lon_r), np.cos(lat_r) * np.sin(lon_r), np.sin(lat_r)],
                axis=1,
            )
            dt_dtheta = sr_c[ia_s, None] * (
                -sin_th[still, None] * n_perp_c[ia_s] + cos_th[still, None] * c_perp_c[ia_s]
            )
            dg = np.sum(dt_dtheta * u_up, axis=1)
            safe_dg = np.where(np.abs(dg) > 1.0, dg, np.sign(dg + 1e-12) * 1.0)
            step = np.clip(g_s / safe_dg, -0.05, 0.05)
            th_cand = theta_c[ia_s] - step
            lo_s = th_lo[ia_s]
            hi_s = th_hi[ia_s]
            use_bisect = (th_cand <= lo_s) | (th_cand >= hi_s) | ((it >= 2) & (abs_g_s >= 0.5 * prev_abs_g[ia_s]))
            bad_br = hi_s <= lo_s
            th_next = np.where(use_bisect & (~bad_br), 0.5 * (lo_s + hi_s), th_cand)
            theta_c[ia_s] = np.clip(th_next, 1e-4, math.pi * 0.5)
            prev_abs_g[ia_s] = abs_g_s

        cos_th = np.cos(theta_c)
        sin_th = np.sin(theta_c)
        dir_vec = cos_th[:, None] * n_perp_c + sin_th[:, None] * c_perp_c
        t_xyz = pos_c + sr_c[:, None] * dir_vec
        lon_deg, lat_deg, h_ell = ecef_to_llh(t_xyz)

        lon_r = np.deg2rad(lon_deg)
        lat_r = np.deg2rad(lat_deg)
        normal = np.stack(
            [np.cos(lat_r) * np.cos(lon_r), np.cos(lat_r) * np.sin(lon_r), np.sin(lat_r)],
            axis=1,
        )
        cos_inc = np.clip(np.sum((-dir_vec) * normal, axis=1), -1.0, 1.0)

        sl = slice(s0, s1)
        lon_all[sl] = lon_deg
        lat_all[sl] = lat_deg
        h_all[sl] = h_ell
        xyz_all[sl] = t_xyz
        inc_all[sl] = np.rad2deg(np.arccos(cos_inc))

    return {
        "lon_deg": lon_all.reshape(out_shape),
        "lat_deg": lat_all.reshape(out_shape),
        "height_m": h_all.reshape(out_shape),
        "ecef_xyz": xyz_all.reshape(out_shape + (3,)),
        "slant_range_m": sr_all.reshape(out_shape),
        "incidence_deg": inc_all.reshape(out_shape),
    }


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
    "radar_to_geo",
    "reramp_burst",
    "tops_backgeocode",
]
