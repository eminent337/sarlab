"""Optional transparent PyTorch-CUDA GPU acceleration for 2-D FFT SAR/InSAR ops."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def gpu_info() -> Dict[str, Any]:
    """Inspect optional PyTorch-CUDA availability without importing torch unnecessarily if absent."""
    try:
        import torch  # type: ignore

        cuda = bool(torch.cuda.is_available())
        name = str(torch.cuda.get_device_name(0)) if cuda else None
        return {
            "cuda_available": cuda,
            "device_name": name,
            "torch_version": getattr(torch, "__version__", None),
            "backend": "torch-cuda" if cuda else "scipy-cpu",
        }
    except ImportError:
        return {
            "cuda_available": False,
            "device_name": None,
            "torch_version": None,
            "backend": "scipy-cpu",
        }


def should_use_cuda(device: str = "auto") -> bool:
    """Resolve requested compute device ('auto' | 'cuda' | 'cpu')."""
    mode = device.strip().lower()
    if mode == "cpu":
        return False
    info = gpu_info()
    if mode == "cuda":
        if not info["cuda_available"]:
            raise RuntimeError(
                "CUDA GPU requested (device='cuda') but PyTorch CUDA is unavailable. "
                "Install with: pip install 'sarlab[gpu]' on a CUDA machine or use device='auto'/'cpu'."
            )
        return True
    return bool(info["cuda_available"])


def fft2_cross_power_cuda(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute normalized 2-D FFT cross-power correlation map on CUDA via PyTorch."""
    import torch  # type: ignore

    with torch.no_grad():
        ta = torch.as_tensor(np.asarray(a, dtype=np.float64), device="cuda")
        tb = torch.as_tensor(np.asarray(b, dtype=np.float64), device="cuda")
        cross = torch.fft.fft2(ta) * torch.conj(torch.fft.fft2(tb))
        cps = cross / torch.clamp(torch.abs(cross), min=1e-12)
        corr = torch.fft.ifft2(cps).real
        return corr.detach().cpu().numpy().astype(np.float64)


def goldstein_patches_cuda(
    phasor: np.ndarray,
    coh: Optional[np.ndarray],
    rows: List[int],
    cols: List[int],
    patch: int,
    alpha_max: float,
    use_adaptive: bool,
) -> Tuple[np.ndarray, float]:
    """Run batched Baran-Goldstein 2-D FFT filtering over all patches on CUDA."""
    import torch  # type: ignore

    h, w = phasor.shape
    blocks = np.empty((len(rows) * len(cols), patch, patch), dtype=np.complex128)
    alphas = np.empty(len(rows) * len(cols), dtype=np.float64)
    idx = 0
    for r0 in rows:
        for c0 in cols:
            blocks[idx] = phasor[r0 : r0 + patch, c0 : c0 + patch]
            if use_adaptive and coh is not None:
                cb = coh[r0 : r0 + patch, c0 : c0 + patch]
                cf = cb[np.isfinite(cb)]
                mg = float(np.mean(cf)) if cf.size > 0 else 0.5
                alphas[idx] = float(np.clip(1.0 - mg, 0.05, alpha_max))
            else:
                alphas[idx] = alpha_max
            idx += 1

    with torch.no_grad():
        tb = torch.as_tensor(blocks, device="cuda", dtype=torch.complex128)
        ta = torch.as_tensor(alphas, device="cuda", dtype=torch.float64)[:, None, None]
        spec = torch.fft.fft2(tb)
        mag = torch.abs(spec)
        max_mag = mag.amax(dim=(-2, -1), keepdim=True)
        safe_max = torch.clamp(max_mag, min=1e-12)
        filt = torch.where(max_mag > 1e-12, torch.pow(mag / safe_max, ta), torch.ones_like(mag))
        filtered_blocks = torch.fft.ifft2(spec * filt).detach().cpu().numpy()

    win1d = np.hanning(patch)
    win2d = np.outer(win1d, win1d) + 1e-6
    acc = np.zeros((h, w), dtype=np.complex128)
    wt = np.zeros((h, w), dtype=np.float64)
    idx = 0
    for r0 in rows:
        for c0 in cols:
            acc[r0 : r0 + patch, c0 : c0 + patch] += filtered_blocks[idx] * win2d
            wt[r0 : r0 + patch, c0 : c0 + patch] += win2d
            idx += 1

    out = np.angle(acc / np.maximum(wt, 1e-12))
    mean_alpha = float(np.mean(alphas)) if alphas.size > 0 else alpha_max
    return out, mean_alpha


def geo_to_radar_cuda(
    t_orb: np.ndarray,
    p_orb: np.ndarray,
    v_orb: np.ndarray,
    p_tgt: np.ndarray,
    eta_init: np.ndarray,
    t_min: float,
    t_max: float,
    max_iter: int = 10,
    tol_s: float = 1e-9,
    chunk_size: int = 500_000,
    torch_device: str = "cuda",
) -> Tuple[np.ndarray, np.ndarray]:
    """Batched ``torch.float64`` cubic Hermite PVA zero-Doppler Newton solver on CUDA."""
    import torch  # type: ignore

    n_pts = p_tgt.shape[0]
    eta_out = np.empty(n_pts, dtype=np.float64)
    pos_out = np.empty((n_pts, 3), dtype=np.float64)

    with torch.no_grad():
        tt = torch.as_tensor(np.asarray(t_orb, dtype=np.float64), device=torch_device, dtype=torch.float64)
        tp = torch.as_tensor(np.asarray(p_orb, dtype=np.float64), device=torch_device, dtype=torch.float64)
        tv = torch.as_tensor(np.asarray(v_orb, dtype=np.float64), device=torch_device, dtype=torch.float64)
        n_osv = tt.shape[0]

        def _eval_pva(q: "torch.Tensor") -> Tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:
            idx = torch.searchsorted(tt, q, right=True) - 1
            idx = torch.clamp(idx, 0, n_osv - 2)
            t0 = tt[idx]
            dt = tt[idx + 1] - t0
            u = (q - t0) / dt
            u2 = u * u
            u3 = u2 * u
            dt_c = dt.unsqueeze(1)
            p0, p1 = tp[idx], tp[idx + 1]
            v0, v1 = tv[idx], tv[idx + 1]

            h00 = (2.0 * u3 - 3.0 * u2 + 1.0).unsqueeze(1)
            h10 = (u3 - 2.0 * u2 + u).unsqueeze(1)
            h01 = (-2.0 * u3 + 3.0 * u2).unsqueeze(1)
            h11 = (u3 - u2).unsqueeze(1)

            dh00 = (6.0 * u2 - 6.0 * u).unsqueeze(1)
            dh10 = (3.0 * u2 - 4.0 * u + 1.0).unsqueeze(1)
            dh01 = (-6.0 * u2 + 6.0 * u).unsqueeze(1)
            dh11 = (3.0 * u2 - 2.0 * u).unsqueeze(1)

            ddh00 = (12.0 * u - 6.0).unsqueeze(1)
            ddh10 = (6.0 * u - 4.0).unsqueeze(1)
            ddh01 = (-12.0 * u + 6.0).unsqueeze(1)
            ddh11 = (6.0 * u - 2.0).unsqueeze(1)

            pos = h00 * p0 + h10 * dt_c * v0 + h01 * p1 + h11 * dt_c * v1
            vel = (dh00 * p0 + dh10 * dt_c * v0 + dh01 * p1 + dh11 * dt_c * v1) / dt_c
            acc = (ddh00 * p0 + ddh10 * dt_c * v0 + ddh01 * p1 + ddh11 * dt_c * v1) / (dt_c * dt_c)
            return pos, vel, acc

        cs = max(1, int(chunk_size))
        for s0 in range(0, n_pts, cs):
            s1 = min(n_pts, s0 + cs)
            tgt = torch.as_tensor(p_tgt[s0:s1], device=torch_device, dtype=torch.float64)
            eta = torch.as_tensor(eta_init[s0:s1], device=torch_device, dtype=torch.float64)
            for _ in range(max(1, int(max_iter))):
                pos, vel, acc = _eval_pva(eta)
                diff = pos - tgt
                f = torch.sum(diff * vel, dim=1)
                fp = torch.sum(vel * vel, dim=1) + torch.sum(diff * acc, dim=1)
                safe_fp = torch.where(torch.abs(fp) > 1e-6, fp, torch.ones_like(fp))
                step = torch.where(torch.abs(fp) > 1e-6, f / safe_fp, torch.zeros_like(f))
                eta_next = torch.clamp(eta - step, float(t_min), float(t_max))
                max_step = float(torch.max(torch.abs(eta_next - eta)).item())
                eta = eta_next
                if max_step < float(tol_s):
                    break
            pos_f, _vel_f, _acc_f = _eval_pva(eta)
            eta_out[s0:s1] = eta.detach().cpu().numpy()
            pos_out[s0:s1] = pos_f.detach().cpu().numpy()

    return eta_out, pos_out


def radar_to_geo_cuda(
    pos_u: np.ndarray,
    n_perp_u: np.ndarray,
    c_perp_u: np.ndarray,
    inv_idx: np.ndarray,
    sr_all: np.ndarray,
    dem_arr: Optional[np.ndarray],
    dem_inv_abcdef: Optional[Tuple[float, float, float, float, float, float]],
    re_init: float,
    default_h: float,
    geoid_offset_m: float,
    max_iter: int = 40,
    tol_m: float = 1e-3,
    chunk_size: int = 500_000,
    torch_device: str = "cuda",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Batched ``torch.float64`` Range-Doppler-DEM Newton solver on CUDA (EPSG:4326 DEM)."""
    import math
    import torch  # type: ignore

    wgs_a = 6378137.0
    wgs_f = 1.0 / 298.257223563
    wgs_b = wgs_a * (1.0 - wgs_f)
    wgs_e2 = wgs_f * (2.0 - wgs_f)
    wgs_ep2 = (wgs_a * wgs_a - wgs_b * wgs_b) / (wgs_b * wgs_b)
    rad2deg = 180.0 / math.pi
    deg2rad = math.pi / 180.0

    n_pts = sr_all.shape[0]
    lon_out = np.empty(n_pts, dtype=np.float64)
    lat_out = np.empty(n_pts, dtype=np.float64)
    h_out = np.empty(n_pts, dtype=np.float64)
    xyz_out = np.empty((n_pts, 3), dtype=np.float64)

    with torch.no_grad():
        t_pos_u = torch.as_tensor(pos_u, device=torch_device, dtype=torch.float64)
        t_n_u = torch.as_tensor(n_perp_u, device=torch_device, dtype=torch.float64)
        t_c_u = torch.as_tensor(c_perp_u, device=torch_device, dtype=torch.float64)
        t_pnorm_u = torch.linalg.norm(t_pos_u, dim=1)
        t_dem = (
            torch.as_tensor(dem_arr, device=torch_device, dtype=torch.float64)
            if dem_arr is not None
            else None
        )
        dh, dw = (t_dem.shape[0], t_dem.shape[1]) if t_dem is not None else (0, 0)

        def _ecef_to_llh(xyz: "torch.Tensor") -> Tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:
            x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
            p = torch.hypot(x, y)
            lon = torch.atan2(y, x)
            th = torch.atan2(z * wgs_a, torch.clamp(p * wgs_b, min=1e-12))
            st, ct = torch.sin(th), torch.cos(th)
            lat = torch.atan2(z + wgs_ep2 * wgs_b * (st ** 3), p - wgs_e2 * wgs_a * (ct ** 3))
            for _ in range(2):
                sl = torch.sin(lat)
                nc = wgs_a / torch.sqrt(1.0 - wgs_e2 * sl * sl)
                cl = torch.cos(lat)
                hv = torch.where(torch.abs(cl) > 1e-6, p / cl - nc, torch.abs(z) - wgs_b)
                lat = torch.atan2(z, torch.clamp(p * (1.0 - wgs_e2 * nc / torch.clamp(nc + hv, min=1e-12)), min=1e-12))
                lat = torch.where(p < 1e-6, torch.sign(z) * (math.pi * 0.5), lat)
            sl = torch.sin(lat)
            nc = wgs_a / torch.sqrt(1.0 - wgs_e2 * sl * sl)
            cl = torch.cos(lat)
            hv = torch.where(torch.abs(cl) > 1e-6, p / cl - nc, torch.abs(z) - wgs_b)
            return lon * rad2deg, lat * rad2deg, hv

        def _sample_dem(lon_d: "torch.Tensor", lat_d: "torch.Tensor") -> "torch.Tensor":
            if t_dem is None or dem_inv_abcdef is None:
                return torch.full_like(lon_d, float(default_h) + float(geoid_offset_m))
            ia, ib, ic, id_, ie, if_ = dem_inv_abcdef
            cols = torch.clamp((ia * lon_d + ib * lat_d + ic) - 0.5, 0.0, float(dw - 1))
            rows = torch.clamp((id_ * lon_d + ie * lat_d + if_) - 0.5, 0.0, float(dh - 1))
            c0 = torch.clamp(torch.floor(cols).long(), 0, dw - 1)
            r0 = torch.clamp(torch.floor(rows).long(), 0, dh - 1)
            c1 = torch.clamp(c0 + 1, 0, dw - 1)
            r1 = torch.clamp(r0 + 1, 0, dh - 1)
            fc = cols - c0.to(torch.float64)
            fr = rows - r0.to(torch.float64)
            v00 = t_dem[r0, c0]
            v01 = t_dem[r0, c1]
            v10 = t_dem[r1, c0]
            v11 = t_dem[r1, c1]
            h = (1.0 - fr) * ((1.0 - fc) * v00 + fc * v01) + fr * ((1.0 - fc) * v10 + fc * v11)
            return h + float(geoid_offset_m)

        if t_dem is not None:
            h_min_dem = float(torch.min(t_dem).item()) + float(geoid_offset_m) - 500.0
            h_max_dem = float(torch.max(t_dem).item()) + float(geoid_offset_m) + 500.0
        else:
            h_min_dem = float(default_h) + float(geoid_offset_m) - 500.0
            h_max_dem = float(default_h) + float(geoid_offset_m) + 500.0
        r_lo = 6356000.0 + h_min_dem
        r_hi = 6379000.0 + h_max_dem

        cs = max(1, int(chunk_size))
        for s0 in range(0, n_pts, cs):
            s1 = min(n_pts, s0 + cs)
            iu = torch.as_tensor(inv_idx[s0:s1], device=torch_device, dtype=torch.long)
            pos_c = t_pos_u[iu]
            pn_c = t_pnorm_u[iu]
            n_c = t_n_u[iu]
            c_c = t_c_u[iu]
            sr_c = torch.as_tensor(sr_all[s0:s1], device=torch_device, dtype=torch.float64)
            denom = torch.clamp(2.0 * pn_c * sr_c, min=1e-6)
            cos_t0 = torch.clamp((pn_c * pn_c + sr_c * sr_c - re_init * re_init) / denom, -1.0, 1.0)
            cos_lo = torch.clamp((pn_c * pn_c + sr_c * sr_c - r_lo * r_lo) / denom, -1.0, 1.0)
            cos_hi = torch.clamp((pn_c * pn_c + sr_c * sr_c - r_hi * r_hi) / denom, -1.0, 1.0)
            th_lo = torch.clamp(torch.acos(cos_lo), 1e-4, math.pi * 0.5)
            th_hi = torch.clamp(torch.acos(cos_hi), 1e-4, math.pi * 0.5)
            th = torch.clamp(torch.acos(cos_t0), th_lo, th_hi)
            prev_abs_g = torch.full_like(th, float("inf"))
            for it in range(max(1, int(max_iter))):
                ct, st = torch.cos(th), torch.sin(th)
                dir_v = ct.unsqueeze(1) * n_c + st.unsqueeze(1) * c_c
                t_xyz = pos_c + sr_c.unsqueeze(1) * dir_v
                lon_d, lat_d, h_e = _ecef_to_llh(t_xyz)
                g = h_e - _sample_dem(lon_d, lat_d)
                abs_g = torch.abs(g)
                if float(torch.max(abs_g).item()) < float(tol_m):
                    break
                # Tighten strict bracket using sign of g = h_ell - h_dem
                th_lo = torch.where(g < 0.0, torch.maximum(th_lo, th), th_lo)
                th_hi = torch.where(g > 0.0, torch.minimum(th_hi, th), th_hi)
                lr = lon_d * deg2rad
                ar = lat_d * deg2rad
                u_up = torch.stack([torch.cos(ar) * torch.cos(lr), torch.cos(ar) * torch.sin(lr), torch.sin(ar)], dim=1)
                dt_dth = sr_c.unsqueeze(1) * (-st.unsqueeze(1) * n_c + ct.unsqueeze(1) * c_c)
                dg = torch.sum(dt_dth * u_up, dim=1)
                safe_dg = torch.where(torch.abs(dg) > 1.0, dg, torch.sign(dg + 1e-12))
                step = torch.clamp(g / safe_dg, -0.05, 0.05)
                th_cand = th - step
                # Bisect strictly if Newton leaves bracket or stalls on steep terrain slope
                use_bisect = (th_cand <= th_lo) | (th_cand >= th_hi) | ((it >= 2) & (abs_g >= 0.5 * prev_abs_g))
                bad_br = th_hi <= th_lo
                th_next = torch.where(use_bisect & (~bad_br), 0.5 * (th_lo + th_hi), th_cand)
                th = torch.where(abs_g < float(tol_m), th, torch.clamp(th_next, 1e-4, math.pi * 0.5))
                prev_abs_g = abs_g

            ct, st = torch.cos(th), torch.sin(th)
            dir_v = ct.unsqueeze(1) * n_c + st.unsqueeze(1) * c_c
            t_xyz = pos_c + sr_c.unsqueeze(1) * dir_v
            lon_d, lat_d, h_e = _ecef_to_llh(t_xyz)
            lon_out[s0:s1] = lon_d.detach().cpu().numpy()
            lat_out[s0:s1] = lat_d.detach().cpu().numpy()
            h_out[s0:s1] = h_e.detach().cpu().numpy()
            xyz_out[s0:s1] = t_xyz.detach().cpu().numpy()

    return lon_out, lat_out, h_out, xyz_out


__all__ = [
    "fft2_cross_power_cuda",
    "geo_to_radar_cuda",
    "goldstein_patches_cuda",
    "gpu_info",
    "radar_to_geo_cuda",
    "should_use_cuda",
]
