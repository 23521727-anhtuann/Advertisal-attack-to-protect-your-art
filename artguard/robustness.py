"""Kiểm tra độ bền của nhiễu trước các biến đổi thường gặp khi tranh được đăng lên mạng.

Kẻ tấn công (hoặc chính mạng xã hội) có thể nén JPEG, làm mờ, thu nhỏ ảnh trước khi
train. Tạo các bản biến đổi của tranh đã bảo vệ, sau đó train DreamBooth lại trên chúng
(xem notebook) để xem bảo vệ còn hiệu quả không.
"""

from __future__ import annotations

import io
import shutil
from pathlib import Path
from typing import Callable, Dict

import numpy as np
from PIL import Image, ImageFilter

from .data import list_images


def jpeg(img: Image.Image, quality: int = 75) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def blur(img: Image.Image, radius: float = 1.0) -> Image.Image:
    return img.filter(ImageFilter.GaussianBlur(radius))


def resize_roundtrip(img: Image.Image, scale: float = 0.5) -> Image.Image:
    w, h = img.size
    small = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.BICUBIC)
    return small.resize((w, h), Image.BICUBIC)


def gaussian_noise(img: Image.Image, std: float = 4.0, seed: int = 0) -> Image.Image:
    rng = np.random.default_rng(seed)
    x = np.asarray(img, dtype=np.float32) + rng.normal(0, std, size=(img.size[1], img.size[0], 3))
    return Image.fromarray(np.clip(np.rint(x), 0, 255).astype(np.uint8))


TRANSFORMS: Dict[str, Callable[[Image.Image], Image.Image]] = {
    "jpeg75": lambda im: jpeg(im, 75),
    "jpeg50": lambda im: jpeg(im, 50),
    "blur1": lambda im: blur(im, 1.0),
    "resize0.5": lambda im: resize_roundtrip(im, 0.5),
    "noise4": lambda im: gaussian_noise(im, 4.0),
}


def make_variant(src_dir, dst_dir, name: str) -> Path:
    """Áp dụng biến đổi ``name`` (khoá trong TRANSFORMS) cho mọi ảnh, lưu PNG cùng tên."""
    fn = TRANSFORMS[name]
    dst = Path(dst_dir)
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    for p in list_images(src_dir):
        fn(Image.open(p).convert("RGB")).save(dst / f"{p.stem}.png")
    return dst
