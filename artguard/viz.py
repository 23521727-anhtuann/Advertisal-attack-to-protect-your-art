"""Hiển thị kết quả trong notebook (matplotlib)."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
from PIL import Image

from .data import list_images


def _finish(fig, save_to=None):
    """Hiện hình trong notebook và (nếu có) lưu PNG để dùng cho slide / báo cáo."""
    import matplotlib.pyplot as plt

    if save_to:
        Path(save_to).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_to, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def show_folder(folder, title: str = "", n: int = 6, size: float = 3.0, save_to=None):
    import matplotlib.pyplot as plt

    paths = list_images(folder)[:n]
    if not paths:
        print(f"[trống] {folder}")
        return
    fig, axes = plt.subplots(1, len(paths), figsize=(size * len(paths), size + 0.4), squeeze=False)
    for ax, p in zip(axes[0], paths):
        ax.imshow(Image.open(p).convert("RGB"))
        ax.set_title(p.stem[-24:], fontsize=8)
        ax.axis("off")
    if title:
        fig.suptitle(title, fontsize=12, fontweight="bold")
    plt.tight_layout()
    _finish(fig, save_to)


def show_clean_vs_protected(clean_dir, protected_dir, n: int = 4, amplify: float = 10.0, save_to=None):
    """3 hàng: tranh sạch / tranh đã bảo vệ / |nhiễu| phóng đại."""
    import matplotlib.pyplot as plt

    clean = {p.stem: p for p in list_images(clean_dir)}
    pairs = [(clean[p.stem], p) for p in list_images(protected_dir) if p.stem in clean][:n]
    if not pairs:
        print("Không có cặp ảnh nào để so sánh.")
        return
    fig, axes = plt.subplots(3, len(pairs), figsize=(3.2 * len(pairs), 10), squeeze=False)
    for i, (c, p) in enumerate(pairs):
        a = np.asarray(Image.open(c).convert("RGB"), dtype=np.float32)
        b = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32)
        if a.shape != b.shape:
            a = np.asarray(Image.open(c).convert("RGB").resize(b.shape[1::-1]), dtype=np.float32)
        d = np.abs(b - a)
        axes[0][i].imshow(a.astype(np.uint8))
        axes[0][i].set_title(f"Sạch: {c.stem[-22:]}", fontsize=8)
        axes[1][i].imshow(b.astype(np.uint8))
        axes[1][i].set_title("Đã bảo vệ", fontsize=8)
        axes[2][i].imshow(np.clip(d * amplify, 0, 255).astype(np.uint8))
        axes[2][i].set_title(f"|nhiễu| x{amplify:g} (max={d.max():.0f})", fontsize=8)
        for r in range(3):
            axes[r][i].axis("off")
    plt.tight_layout()
    _finish(fig, save_to)


def show_generation_comparison(
    gen_dirs: Sequence, labels: Sequence[str], n: int = 4, prompts: Optional[List[str]] = None, size: float = 2.6,
    save_dir=None,
):
    """Với mỗi prompt: mỗi hàng là một mô hình (vd. baseline vs defended)."""
    import matplotlib.pyplot as plt

    gen_dirs = [Path(g) for g in gen_dirs]
    subs = sorted(d.name for d in gen_dirs[0].iterdir() if d.is_dir())
    if prompts:
        from .generate import norm_prompt

        wanted = {norm_prompt(p) for p in prompts}
        subs = [s for s in subs if s in wanted]
    for sub in subs:
        fig, axes = plt.subplots(len(gen_dirs), n, figsize=(size * n, size * len(gen_dirs) + 0.5), squeeze=False)
        for r, (g, lab) in enumerate(zip(gen_dirs, labels)):
            paths = list_images(g / sub)[:n]
            for c in range(n):
                ax = axes[r][c]
                ax.axis("off")
                if c < len(paths):
                    ax.imshow(Image.open(paths[c]).convert("RGB"))
                if c == 0:
                    ax.set_title(lab, fontsize=10, loc="left", fontweight="bold")
        fig.suptitle(sub.replace("_", " "), fontsize=11)
        plt.tight_layout()
        _finish(fig, save_dir and Path(save_dir) / f"{sub}.png")


def plot_style_rates(result: dict, save_to=None):
    """Biểu đồ cột: % ảnh sinh ra bị giám khảo nhận là của hoạ sĩ (thấp = bảo vệ tốt)."""
    import matplotlib.pyplot as plt

    from .benchmark import LABELS

    models = result["models"]
    names = [LABELS.get(k, f"BẢO VỆ\n({k})") for k in models]
    vals = [100 * models[k]["style_rate"] for k in models]
    colors = ["#9aa0a6" if k == "sd_base" else "#e8743b" if k == "clean" else "#19a979" for k in models]
    fig, ax = plt.subplots(figsize=(1.9 * len(names) + 2, 3.6))
    ax.bar(names, vals, color=colors)
    for i, v in enumerate(vals):
        ax.text(i, v + 1, f"{v:.0f}%", ha="center", fontsize=10)
    ax.set_ylim(0, 105)
    ax.set_ylabel("% ảnh bị nhận là của hoạ sĩ")
    ax.set_title("Máy có bắt chước được phong cách không? (thấp hơn = bảo vệ tốt hơn)")
    ax.tick_params(axis="x", labelsize=8)
    plt.tight_layout()
    _finish(fig, save_to)


def plot_tradeoff(rows: list, save_to=None):
    """Quét pgd_eps: độ khó thấy (PSNR) và hiệu quả bảo vệ (tỉ lệ nhận diện phong cách)."""
    import matplotlib.pyplot as plt

    eps = [r["eps"] for r in rows]
    fig, ax1 = plt.subplots(figsize=(6, 3.6))
    ax1.plot(eps, [r["psnr"] for r in rows], "o-", color="#5b8def", label="PSNR (dB) - khó thấy")
    ax1.set_xlabel("pgd_eps (độ mạnh nhiễu)")
    ax1.set_ylabel("PSNR (dB)", color="#5b8def")
    ax2 = ax1.twinx()
    ax2.plot(eps, [100 * r["style_rate"] for r in rows], "s--", color="#e8743b", label="% nhận diện phong cách")
    ax2.set_ylabel("% nhận diện phong cách", color="#e8743b")
    ax1.set_title("Đánh đổi: nhiễu càng mạnh -> càng dễ thấy nhưng bảo vệ càng tốt")
    plt.tight_layout()
    _finish(fig, save_to)
