"""Handcrafted forensic / structural features.

Everything here runs with numpy + PIL + OpenCV + scikit-image only, so it
executes in any environment (including without a GPU or torch). These features
are a legitimate but intentionally *weak* baseline for AI detection:

  * radial FFT power spectrum  -- diffusion/GAN images often have abnormal
    high-frequency energy or periodic grid artefacts vs. camera+JPEG images.
  * Error Level Analysis (ELA) -- localises recompression inconsistencies;
    useful for spliced / inpainted regions. NOT AI-specific on its own.
  * noise residual             -- synthetic content often has different
    local noise statistics than sensor noise.
  * blockiness                 -- real photos usually carry 8x8 JPEG block
    structure; some AI images saved lossless do not.
  * colour statistics          -- weak global cue.

They feed two things: a global feature vector (for the fully-AI classifier when
deep features are unavailable, and concatenated with deep features when they
are) and per-patch maps (for the partial-edit heatmap).
"""
from __future__ import annotations
from io import BytesIO
import numpy as np
from PIL import Image
import cv2

from .config import Config


# ----------------------------- basic maps ---------------------------------- #

def ela_map(rgb: np.ndarray, quality: int = 90) -> np.ndarray:
    """Error Level Analysis map (HxW float32), mean abs diff after JPEG re-save."""
    buf = BytesIO()
    Image.fromarray(rgb).save(buf, "JPEG", quality=quality)
    buf.seek(0)
    recomp = np.asarray(Image.open(buf).convert("RGB")).astype(np.int16)
    diff = np.abs(rgb.astype(np.int16) - recomp).astype(np.float32)
    return diff.mean(axis=2)


def noise_residual(gray: np.ndarray) -> np.ndarray:
    """High-pass residual (HxW float32): image minus a mild gaussian denoise."""
    den = cv2.GaussianBlur(gray, (3, 3), 0).astype(np.float32)
    return gray.astype(np.float32) - den


def radial_power_spectrum(gray: np.ndarray, nbins: int) -> np.ndarray:
    """Azimuthally-averaged log power spectrum, z-normalised (length nbins)."""
    g = gray.astype(np.float32)
    g = g - g.mean()
    f = np.fft.fftshift(np.fft.fft2(g))
    psd = (np.abs(f) ** 2)
    h, w = g.shape
    cy, cx = h // 2, w // 2
    yy, xx = np.indices((h, w))
    r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    r /= r.max() + 1e-9
    edges = np.linspace(0, 1, nbins + 1)
    prof = np.zeros(nbins, np.float32)
    for i in range(nbins):
        m = (r >= edges[i]) & (r < edges[i + 1])
        if m.any():
            prof[i] = psd[m].mean()
    prof = np.log1p(prof)
    return (prof - prof.mean()) / (prof.std() + 1e-6)


def blockiness(gray: np.ndarray) -> float:
    """Ratio of gradient energy ON 8x8 JPEG block edges vs. OFF them.

    ~1.0 => no block structure (often lossless/AI); >1 => JPEG blocking present.
    """
    g = gray.astype(np.float32)
    dh = np.abs(np.diff(g, axis=1))
    dv = np.abs(np.diff(g, axis=0))
    on_h = dh[:, 7::8].mean() if dh[:, 7::8].size else 0.0
    off_h = dh.mean() + 1e-6
    on_v = dv[7::8, :].mean() if dv[7::8, :].size else 0.0
    off_v = dv.mean() + 1e-6
    return float(0.5 * (on_h / off_h + on_v / off_v))


# --------------------------- global feature vector ------------------------- #

def global_vector(rgb: np.ndarray, cfg: Config) -> np.ndarray:
    """A single ~40-dim forensic descriptor for the whole image."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    # resize a square copy for a stable-length spectrum
    sq = cv2.resize(gray, (cfg.fft_size, cfg.fft_size), interpolation=cv2.INTER_AREA)
    spec = radial_power_spectrum(sq, cfg.radial_bins)                 # nbins

    ela = ela_map(rgb, cfg.ela_quality)
    ela_stats = np.array([ela.mean(), ela.std(),
                          np.percentile(ela, 95), ela.max()], np.float32) / 255.0

    res = noise_residual(gray)
    noise_stats = np.array([res.std(), np.abs(res).mean()], np.float32) / 255.0

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    col_stats = np.array([hsv[..., 1].mean() / 255.0,   # saturation
                          hsv[..., 2].std() / 255.0,     # value spread
                          rgb.reshape(-1, 3).std(0).mean() / 255.0], np.float32)

    blk = np.array([blockiness(gray)], np.float32)

    return np.concatenate([spec, ela_stats, noise_stats, col_stats, blk]).astype(np.float32)


def global_vector_names(cfg: Config) -> list[str]:
    names = [f"spec_{i}" for i in range(cfg.radial_bins)]
    names += ["ela_mean", "ela_std", "ela_p95", "ela_max",
              "noise_std", "noise_abs_mean",
              "sat_mean", "val_std", "rgb_std", "blockiness"]
    return names


# ----------------------------- per-patch maps ------------------------------ #

def patch_forensic_scores(rgb: np.ndarray, cfg: Config):
    """Per-patch forensic suspicion in [0,1] (uncalibrated) plus grid geometry.

    Returns (score_grid HxW over patch centres, coords list). The score blends
    local ELA energy, local noise, and local high-frequency content. This is a
    *heuristic* locator of unusual regions, not an AI proof -- a trained
    patch classifier (classifier.py) can replace it when available.
    """
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    ela = ela_map(rgb, cfg.ela_quality)
    res = np.abs(noise_residual(gray))
    # local high-frequency via laplacian magnitude
    lap = np.abs(cv2.Laplacian(gray.astype(np.float32), cv2.CV_32F))

    H, W = gray.shape
    p, s = cfg.patch, cfg.stride
    ys = list(range(0, max(1, H - p + 1), s))
    xs = list(range(0, max(1, W - p + 1), s))
    grid = np.zeros((len(ys), len(xs)), np.float32)
    coords = []
    for iy, y in enumerate(ys):
        for ix, x in enumerate(xs):
            e = ela[y:y + p, x:x + p].mean()
            n = res[y:y + p, x:x + p].mean()
            l = lap[y:y + p, x:x + p].mean()
            grid[iy, ix] = e + n + l
            coords.append((y, x, iy, ix))

    # normalise to [0,1] across patches (robust min-max)
    lo, hi = np.percentile(grid, 5), np.percentile(grid, 95)
    grid = np.clip((grid - lo) / (hi - lo + 1e-6), 0, 1)
    return grid, coords, (ys, xs, p)


# --------------------- per-patch FEATURE MATRIX (for ML) ------------------- #

def _local_hf_ratio(gray_patch: np.ndarray) -> float:
    """High-frequency energy ratio of a patch via FFT (cheap texture/AI cue)."""
    g = gray_patch.astype(np.float32)
    g = g - g.mean()
    f = np.abs(np.fft.fftshift(np.fft.fft2(g)))
    h, w = g.shape
    cy, cx = h // 2, w // 2
    yy, xx = np.indices((h, w))
    r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    r /= (r.max() + 1e-9)
    hi = f[r > 0.5].sum()
    tot = f.sum() + 1e-9
    return float(hi / tot)


def patch_feature_matrix(rgb: np.ndarray, cfg: Config):
    """Per-patch forensic descriptors for a trained patch classifier.

    Returns (X [n_patches, d], geom, centers, names). Runs anywhere (no torch).
    Each patch vector: [ela_mean, ela_std, noise_std, lap_mean, hf_ratio,
    sat_mean, rgb_std, blockiness_local]. Deep per-patch features (Colab) can be
    concatenated by the caller.
    """
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    ela = ela_map(rgb, cfg.ela_quality)
    res = np.abs(noise_residual(gray))
    lap = np.abs(cv2.Laplacian(gray.astype(np.float32), cv2.CV_32F))
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)

    H, W = gray.shape
    p, s = cfg.patch, cfg.stride
    ys = list(range(0, max(1, H - p + 1), s))
    xs = list(range(0, max(1, W - p + 1), s))
    feats, centers = [], []
    for iy, y in enumerate(ys):
        for ix, x in enumerate(xs):
            gp = gray[y:y + p, x:x + p]
            ep = ela[y:y + p, x:x + p]
            rp = res[y:y + p, x:x + p]
            lp = lap[y:y + p, x:x + p]
            cp = rgb[y:y + p, x:x + p].reshape(-1, 3)
            sp = hsv[y:y + p, x:x + p, 1]
            vec = [ep.mean() / 255.0, ep.std() / 255.0,
                   rp.std() / 255.0, lp.mean() / 255.0,
                   _local_hf_ratio(gp),
                   sp.mean() / 255.0, cp.std(0).mean() / 255.0,
                   blockiness(gp)]
            feats.append(vec)
            centers.append((y + p // 2, x + p // 2, iy, ix))
    X = np.asarray(feats, np.float32)
    geom = (ys, xs, p)
    names = ["ela_mean", "ela_std", "noise_std", "lap_mean", "hf_ratio",
             "sat_mean", "rgb_std", "blockiness"]
    return X, geom, centers, names
