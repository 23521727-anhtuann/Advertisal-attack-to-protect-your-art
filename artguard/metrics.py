"""Đánh giá định lượng cho bài toán bảo vệ TRANH (không phải khuôn mặt).

Repo gốc đánh giá bằng các độ đo khuôn mặt (FDFR, ISM, SER-FIQ) - không áp dụng được
cho tranh. Ở đây dùng hai nhóm độ đo:

1. Độ "vô hình" của nhiễu (tranh sạch vs tranh đã bảo vệ)
   - PSNR (dB, cao = khó thấy), SSIM (gần 1 = khó thấy), LPIPS (thấp = khó thấy),
     L_inf / L2 trên thang pixel 0-255.

2. Hiệu quả chống bắt chước phong cách (ảnh do DreamBooth sinh ra)
   - CLIP style similarity: cosine giữa embedding CLIP của ảnh sinh và trọng tâm
     embedding các tranh gốc của hoạ sĩ. Bảo vệ tốt -> giảm so với baseline.
   - CLIP prompt score: độ khớp ảnh sinh với nội dung prompt (bỏ cụm "sks").
   - BRISQUE (không tham chiếu, cao = chất lượng kém hơn). Bảo vệ tốt -> tăng.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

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


def mimicry_metrics(generated_root, reference_dir, scorer: ClipScorer, prompts: Optional[List[str]] = None) -> Dict:
    """``generated_root`` có các thư mục con theo prompt (bố cục của train_dreambooth.py)."""
    generated_root = Path(generated_root)
    ref = scorer.image_emb(list_images(reference_dir))
    centroid = ref.mean(0)
    centroid /= np.linalg.norm(centroid)

    from .generate import norm_prompt

    prompt_of = {norm_prompt(p): p for p in (prompts or [])}
    per_prompt = {}
    all_paths = []
    for sub in sorted(d for d in generated_root.iterdir() if d.is_dir()):
        paths = list_images(sub)
        if not paths:
            continue
        emb = scorer.image_emb(paths)
        text = prompt_of.get(sub.name, sub.name.replace("_", " "))
        temb = scorer.text_emb([_content_prompt(text)])[0]
        per_prompt[text] = {
            "n": len(paths),
            "clip_style_sim": float((emb @ centroid).mean()),
            "clip_style_max_sim": float((emb @ ref.T).max(1).mean()),
            "clip_prompt_score": float((emb @ temb).mean()),
            "brisque": _brisque(paths),
        }
        all_paths += paths
    if not per_prompt:
        raise ValueError(f"Không có ảnh sinh trong {generated_root}")
    keys = ["clip_style_sim", "clip_style_max_sim", "clip_prompt_score", "brisque"]
    mean = {}
    for k in keys:
        vals = [v[k] for v in per_prompt.values() if v[k] is not None]
        mean[k] = float(np.mean(vals)) if vals else None
    return {"mean": mean, "per_prompt": per_prompt, "n_images": len(all_paths)}


def compare(baseline: Dict, defended: Dict) -> Dict:
    """Chênh lệch defended - baseline cho các độ đo trung bình."""
    out = {}
    for k, b in baseline["mean"].items():
        d = defended["mean"].get(k)
        if b is not None and d is not None:
            out[k] = {"baseline": b, "defended": d, "delta": d - b}
    return out


def print_table(title: str, rows: Dict[str, Dict]) -> None:
    print(f"\n{title}")
    print(f"{'metric':<22}{'baseline':>12}{'defended':>12}{'delta':>12}")
    for k, v in rows.items():
        print(f"{k:<22}{v['baseline']:>12.4f}{v['defended']:>12.4f}{v['delta']:>+12.4f}")


def evaluate(cfg, defended_gen_dir, baseline_gen_dir=None, protected_512_dir=None, save: bool = True, suffix: str = "") -> Dict:
    """Đánh giá đầy đủ và lưu metrics_<attack>.json trong thư mục thí nghiệm."""
    result: Dict = {"attack": cfg.attack_name, "pgd_eps": cfg.pgd_eps}
    if protected_512_dir:
        result["perturbation"] = perturbation_metrics(cfg.set_b, protected_512_dir)
        m = result["perturbation"]["mean"]
        print(
            f"Nhiễu: PSNR={m['psnr']:.2f}dB SSIM={m['ssim']:.4f} "
            f"LPIPS={m.get('lpips', float('nan')):.4f} Linf={m['linf']:.1f}"
        )
    scorer = ClipScorer(cfg.clip_model)
    # tham chiếu phong cách = toàn bộ tranh gốc của hoạ sĩ (bản 512px)
    ref_dir = cfg.set_b if cfg.split_mode == "all" else cfg.data_dir / "_all_clean"
    if cfg.split_mode != "all":
        ref_dir.mkdir(exist_ok=True)
        for d in (cfg.set_a, cfg.set_b):
            for p in list_images(d):
                dst = ref_dir / p.name
                if not dst.exists():
                    dst.write_bytes(p.read_bytes())
    result["defended"] = mimicry_metrics(defended_gen_dir, ref_dir, scorer, cfg.inference_prompts)
    if baseline_gen_dir:
        result["baseline"] = mimicry_metrics(baseline_gen_dir, ref_dir, scorer, cfg.inference_prompts)
        result["comparison"] = compare(result["baseline"], result["defended"])
        print_table("Bắt chước phong cách (baseline = train trên tranh sạch)", result["comparison"])
        print(
            "\nDiễn giải: clip_style_sim GIẢM và brisque TĂNG ở cột defended => nhiễu đã làm hỏng khả năng "
            "bắt chước phong cách."
        )
    if save:
        path = cfg.exp_dir / f"metrics_{cfg.attack_name}{suffix}.json"
        path.write_text(json.dumps(result, indent=2, ensure_ascii=False))
        print(f">>> Đã lưu {path}")
    return result
