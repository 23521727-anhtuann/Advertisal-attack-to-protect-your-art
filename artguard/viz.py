"""Hiển thị kết quả trong notebook (matplotlib)."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
from PIL import Image

from .data import list_images


def show_folder(folder, title: str = "", n: int = 6, size: float = 3.0):
    import matplotlib.pyplot as plt

    paths = list_images(folder)[:n]
    if not paths:
        print(f"[trống] {folder}")
        return
    fig, axes = plt.subplots(1, len(paths), figsize=(size * len(paths), size + 0.4), squeeze=False)
    for ax, p in zip(axes[0], paths):
        ax.imshow(Image.open(p).convert("RGB"))
        ax.set_title(p.stem[:24], fontsize=8)
        ax.axis("off")
    if title:
        fig.suptitle(title, fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.show()


def show_clean_vs_protected(clean_dir, protected_dir, n: int = 4, amplify: float = 10.0):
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
        axes[0][i].set_title(f"Sạch: {c.stem[:18]}", fontsize=8)
        axes[1][i].imshow(b.astype(np.uint8))
        axes[1][i].set_title("Đã bảo vệ", fontsize=8)
        axes[2][i].imshow(np.clip(d * amplify, 0, 255).astype(np.uint8))
        axes[2][i].set_title(f"|nhiễu| x{amplify:g} (max={d.max():.0f})", fontsize=8)
        for r in range(3):
            axes[r][i].axis("off")
    plt.tight_layout()
    plt.show()


def show_generation_comparison(
    gen_dirs: Sequence, labels: Sequence[str], n: int = 4, prompts: Optional[List[str]] = None, size: float = 2.6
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
        plt.show()


def plot_metric_bars(results: dict, keys=("clip_style_sim", "clip_prompt_score", "brisque")):
    """results: {tên: metrics dict của mimicry_metrics} -> biểu đồ cột cho từng độ đo."""
    import matplotlib.pyplot as plt

    names = list(results)
    keys = [k for k in keys if any(results[n]["mean"].get(k) is not None for n in names)]
    fig, axes = plt.subplots(1, len(keys), figsize=(4.2 * len(keys), 3.4), squeeze=False)
    for ax, k in zip(axes[0], keys):
        vals = [results[n]["mean"].get(k) or 0 for n in names]
        ax.bar(names, vals, color=["#5b8def", "#e8743b", "#19a979", "#945ecf", "#13a4b4"][: len(names)])
        ax.set_title(k)
        ax.tick_params(axis="x", rotation=20)
        for i, v in enumerate(vals):
            ax.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    plt.show()
