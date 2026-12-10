from __future__ import annotations

from pathlib import Path

from PIL import Image
import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def get_file_size_mb(path: Path) -> float:
    return path.stat().st_size / (1024 * 1024)


def letterbox_image(
    img: Image.Image,
    target_size: int = 224,
    fill_rgb: tuple[int, int, int] = (114, 114, 114),
) -> tuple[Image.Image, float, int, int]:
    """Resize preserving aspect ratio and pad to (target_size, target_size)."""
    orig_w, orig_h = img.size
    scale = min(target_size / max(orig_w, 1), target_size / max(orig_h, 1))
    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))
    pad_x = (target_size - new_w) // 2
    pad_y = (target_size - new_h) // 2

    resized = img.resize((new_w, new_h), Image.BILINEAR)
    canvas = Image.new("RGB", (target_size, target_size), fill_rgb)
    canvas.paste(resized, (pad_x, pad_y))
    return canvas, scale, pad_x, pad_y