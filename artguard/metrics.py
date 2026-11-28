"""Các độ đo cấp thấp (benchmark.py ghép chúng lại thành bảng kết quả).

Repo gốc dùng độ đo khuôn mặt (FDFR, ISM, SER-FIQ) - không áp dụng được cho tranh.
  - perturbation_metrics: PSNR / SSIM / LPIPS / L_inf giữa tranh sạch và tranh đã bảo vệ
  - ClipScorer: embedding CLIP cho ảnh và văn bản
  - _brisque: chất lượng ảnh không cần tham chiếu (cao = kém)
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np
from PIL import Image

from .data import list_images

_DEVICE = None


def _device():
    global _DEVICE
    if _DEVICE is None:
        import torch

        _DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    return _DEVICE


def _load(path, size: Optional[int] = None) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    if size and img.size != (size, size):
        img = img.resize((size, size), Image.BICUBIC)
    return np.asarray(img)


# ---------------------------------------------------------------------------
# 1. Độ vô hình của nhiễu
# ---------------------------------------------------------------------------
_LPIPS = None


def _lpips_model():
    global _LPIPS
    if _LPIPS is None:
        import lpips

        _LPIPS = lpips.LPIPS(net="alex", verbose=False).to(_device()).eval()
    return _LPIPS


def perturbation_metrics(clean_dir, protected_dir, use_lpips: bool = True) -> Dict:
    """So sánh từng cặp ảnh cùng tên (<stem>.png) giữa ``clean_dir`` và ``protected_dir``."""
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity

    clean = {p.stem: p for p in list_images(clean_dir)}
    rows = []
    for p in list_images(protected_dir):
        if p.stem not in clean:
            continue
        b = _load(p)
        a = _load(clean[p.stem])
        if a.shape != b.shape:
            a = np.asarray(Image.fromarray(a).resize((b.shape[1], b.shape[0]), Image.BICUBIC))
        diff = b.astype(np.float32) - a.astype(np.float32)
        row = {
            "image": p.stem,
            "psnr": float(peak_signal_noise_ratio(a, b, data_range=255)),
            "ssim": float(structural_similarity(a, b, channel_axis=-1, data_range=255)),
            "linf": float(np.abs(diff).max()),
            "l2_rms": float(np.sqrt((diff**2).mean())),
        }
        if use_lpips:
            import torch

            def t(x):
                return torch.from_numpy(x).permute(2, 0, 1)[None].float().div(127.5).sub(1).to(_device())

            with torch.no_grad():
                row["lpips"] = float(_lpips_model()(t(a), t(b)).item())
        rows.append(row)
    if not rows:
        raise ValueError(f"Không có cặp ảnh trùng tên giữa {clean_dir} và {protected_dir}")
    keys = [k for k in rows[0] if k != "image"]
    return {"mean": {k: float(np.mean([r[k] for r in rows])) for k in keys}, "per_image": rows}


# ---------------------------------------------------------------------------
# 2. Hiệu quả chống bắt chước
# ---------------------------------------------------------------------------
class ClipScorer:
    def __init__(self, model_name: str = "openai/clip-vit-large-patch14"):
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self.torch = torch
        self.model = CLIPModel.from_pretrained(model_name).to(_device()).eval()
        self.proc = CLIPProcessor.from_pretrained(model_name)

    def image_emb(self, paths: Sequence[Path], bs: int = 16) -> np.ndarray:
        out = []
        for i in range(0, len(paths), bs):
            imgs = [Image.open(p).convert("RGB") for p in paths[i : i + bs]]
            inp = self.proc(images=imgs, return_tensors="pt").to(_device())
            with self.torch.no_grad():
                e = self.model.get_image_features(**inp)
            out.append(self.torch.nn.functional.normalize(e, dim=-1).cpu().numpy())
        return np.concatenate(out)

    def text_emb(self, texts: Sequence[str]) -> np.ndarray:
        inp = self.proc(text=list(texts), return_tensors="pt", padding=True, truncation=True).to(_device())
        with self.torch.no_grad():
            e = self.model.get_text_features(**inp)
        return self.torch.nn.functional.normalize(e, dim=-1).cpu().numpy()


def _content_prompt(prompt: str) -> str:
    for s in (" in the style of sks artist", " in sks style", "sks "):
        prompt = prompt.replace(s, " ")
    return " ".join(prompt.split()) or "a painting"


def _brisque(paths: Sequence[Path]) -> Optional[float]:
    try:
        import piq
        import torch
    except ImportError:
        return None
    vals = []
    for p in paths:
        x = torch.from_numpy(_load(p)).permute(2, 0, 1)[None].float() / 255.0
        try:
            vals.append(float(piq.brisque(x, data_range=1.0)))
        except Exception:
            pass
    return float(np.mean(vals)) if vals else None
