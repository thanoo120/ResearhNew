"""Cheap, label-free image statistics for the AAWF context estimator (PROTOCOL_V2.md §5.4). They describe HOW an image has
been processed (compression, resampling, smoothing, noise, flatness) and which domain it looks like, not WHETHER it is AI.
14 features, all computed on the normalised 512 px RGB image in well under 0.1 s on CPU."""
from __future__ import annotations

import numpy as np

NAMES = ["lap_var_log", "hf_energy_ratio", "noise_mad", "blockiness_8", "block_grid_peak", "resample_peak", "resample_peak_ratio",
         "flat_fraction", "edge_density", "unique_colours_log", "sat_mean", "grad_kurtosis", "jpeg_dct_zero_frac", "luma_std"]


def _gray(rgb):
    a = rgb.astype(np.float32)
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]


def context_features(rgb: np.ndarray) -> np.ndarray:
    g = _gray(rgb)
    lap = g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:] - 4 * g[1:-1, 1:-1]
    lap_var = float(lap.var())
    F = np.abs(np.fft.fftshift(np.fft.fft2(g - g.mean()))); h, w = g.shape; yy, xx = np.mgrid[:h, :w]
    r = np.hypot(yy - h / 2, xx - w / 2); hf = float(F[r > min(h, w) / 4].sum() / (F.sum() + 1e-9))
    noise = float(np.median(np.abs(lap - np.median(lap))) / 0.6745)
    dx = np.abs(np.diff(g, axis=1)); col = dx.mean(0)
    on = col[7::8].mean(); off = np.delete(col, np.s_[7::8]).mean(); blockiness = float(on / (off + 1e-6))
    prof = col - col.mean(); spec = np.abs(np.fft.rfft(prof)); n = len(prof)
    k8 = int(round(n / 8)); grid_peak = float(spec[k8] / (np.median(spec[1:]) + 1e-9)) if k8 < len(spec) else 0.0
    d2 = np.abs(np.diff(g, 2, axis=1)).mean(0); s2 = np.abs(np.fft.rfft(d2 - d2.mean()))[1:]
    rp = float(s2.max() / (np.median(s2) + 1e-9)); rp_ratio = float(np.sort(s2)[-1] / (np.sort(s2)[-2] + 1e-9))
    gy, gx = np.gradient(g); gm = np.hypot(gx, gy)
    flat = float((gm < 1.0).mean()); edges = float((gm > 30).mean())
    q = (rgb[..., 0].astype(np.int32) >> 2 << 12) | (rgb[..., 1].astype(np.int32) >> 2 << 6) | (rgb[..., 2].astype(np.int32) >> 2)
    uniq = float(np.log1p(len(np.unique(q))))
    mx, mn = rgb.max(-1).astype(np.float32), rgb.min(-1).astype(np.float32); sat = float(((mx - mn) / (mx + 1e-6)).mean())
    v = gm.ravel(); kurt = float(((v - v.mean()) ** 4).mean() / (v.var() ** 2 + 1e-9))
    hh, ww = (h // 8) * 8, (w // 8) * 8; blocks = g[:hh, :ww].reshape(hh // 8, 8, ww // 8, 8).transpose(0, 2, 1, 3) - 128
    from scipy.fft import dctn
    D = dctn(blocks, axes=(2, 3), norm="ortho"); zero = float((np.abs(D[..., 4:, 4:]) < 0.5).mean())
    return np.array([np.log1p(lap_var), hf, noise, blockiness, grid_peak, rp, rp_ratio, flat, edges, uniq, sat, np.log1p(kurt), zero,
                     float(g.std())], dtype=np.float32)
