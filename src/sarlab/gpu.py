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


__all__ = [
    "fft2_cross_power_cuda",
    "goldstein_patches_cuda",
    "gpu_info",
    "should_use_cuda",
]
