"""Configuration for the AI-Generated / AI-Modified Image Detection Module.

A single Config object is threaded through the whole pipeline so that every
stage (forensic features, deep features, heatmap, decision thresholds) is
controlled from one place and nothing is hard-coded deep inside a function.
"""
from __future__ import annotations
from dataclasses import dataclass, field


@dataclass
class Config:
    # ---- image handling ----
    work_size: int = 512          # long edge images are resized to before analysis
    fft_size: int = 256           # FFT is computed on a square of this size (speed)

    # ---- forensic features ----
    ela_quality: int = 90         # JPEG quality used for Error Level Analysis re-save
    radial_bins: int = 32         # number of radial bins in the FFT power spectrum

    # ---- patch / heatmap ----
    patch: int = 64               # patch side length (px) in work-size space
    stride: int = 32              # patch stride (overlap => smoother heatmap)
    heatmap_blur: int = 9         # gaussian blur kernel applied to the raw heatmap
    suspect_thresh: float = 0.60  # per-patch score above which a patch is "suspect"

    # ---- deep features (Colab) ----
    use_deep: bool = True         # attempt CLIP+DINOv2; auto-disabled if torch absent
    clip_model: str = "openai/clip-vit-base-patch32"
    dino_model: str = "facebook/dinov2-small"
    device: str | None = None     # None -> auto (cuda if available else cpu)
    deep_batch_size: int = 128    # batch size for batched CLIP/DINOv2 extraction

    # ---- global-feature input resolution ----
    # If set, the GLOBAL feature vector is computed on the image resized to
    # (global_input_size x global_input_size), matching the resolution the
    # global classifier was trained on (32 for CIFAKE). None -> work-size image.
    # Patch / heatmap analysis is unaffected and still uses work_size.
    global_input_size: int | None = None
    # How a NEW image is brought to global_input_size (inference-side options;
    # defaults reproduce the behaviour the CIFAKE v1 models were trained/tested with):
    #   resize_interp: "auto" (AREA when shrinking, CUBIC when enlarging) | "area" |
    #                  "cubic" | "lanczos" | "linear" | "nearest"
    #   center_crop:   crop to a centred square first (no aspect-ratio squashing)
    #   jpeg_quality:  re-encode at this JPEG quality after resizing (CIFAKE images are
    #                  all stored as 32x32 JPEG q75); None = no re-encode
    global_resize_interp: str = "auto"
    global_center_crop: bool = False
    global_jpeg_quality: int | None = None

    # ---- decision thresholds (defaults are conservative; tune on real data) ----
    t_fully_ai: float = 0.65      # ai_likeness above this -> candidate "fully AI"
    t_authentic: float = 0.35     # ai_likeness below this -> candidate "authentic"
    t_partial_area: float = 0.03  # min suspect-area fraction to call "partial edit"
    t_partial_area_max: float = 0.50  # above this, AI coverage => fully-AI, not partial
    uncertain_band: float = 0.10  # half-width of the band around a threshold = uncertain

    # ---- patch-level AI-edit classifier ----
    t_region_ai: float = 0.55     # mean patch AI-likeness over a region -> AI edit
    patch_suspect_thresh: float = 0.55  # per-patch prob -> patch is "AI-suspect"

    schema_version: str = "0.2"
