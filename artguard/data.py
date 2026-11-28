"""Chuẩn bị dữ liệu tranh và xuất tranh đã được bảo vệ.

Code gốc Anti-DreamBooth làm việc với ảnh vuông 512x512 trong 2 thư mục:
  * set_A: ảnh sạch dùng để train mô hình surrogate
  * set_B: ảnh sẽ được thêm nhiễu (được bảo vệ)
Module này biến một thư mục tranh bất kỳ (nhiều kích thước, jpg/png/webp) thành đúng
định dạng đó, đồng thời lưu lại bản gốc để sau này cộng nhiễu ngược về độ phân giải gốc.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageOps

from .config import ArtGuardConfig

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def list_images(folder) -> List[Path]:
    folder = Path(folder)
    if not folder.exists():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXTS and not p.name.startswith("."))


def _safe_stem(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_") or "img"


def _square_box(w: int, h: int, top_bias: float = 0.3) -> Tuple[int, int, int, int]:
    """Ô vuông lớn nhất; với ảnh dọc đặt lệch lên trên (30%) để giữ khuôn mặt trong tranh chân dung."""
    s = min(w, h)
    left, top = (w - s) // 2, int((h - s) * top_bias)
    return left, top, left + s, top + s


def to_model_input(img: Image.Image, resolution: int, resize_mode: str) -> Tuple[Image.Image, Tuple[int, int, int, int]]:
    """Trả về ảnh vuông ``resolution`` và vùng (box) của ảnh gốc mà nó đại diện."""
    w, h = img.size
    box = (0, 0, w, h) if resize_mode == "resize" else _square_box(w, h)  # "crop"
    out = img.crop(box).resize((resolution, resolution), Image.BICUBIC)
    return out, box


def prepare_dataset(cfg: ArtGuardConfig, input_dir: Optional[str] = None, overwrite: bool = True) -> Dict:
    """Đọc tranh từ ``input_dir`` -> data/{originals,set_A,set_B} + manifest.json."""
    src = Path(input_dir or cfg.input_dir)
    files = list_images(src)
    if not files:
        raise FileNotFoundError(f"Không tìm thấy ảnh trong {src} (hỗ trợ {sorted(IMG_EXTS)})")
    if len(files) > cfg.max_images:
        print(f"Có {len(files)} ảnh, chỉ dùng {cfg.max_images} ảnh đầu (đổi cfg.max_images nếu muốn).")
        files = files[: cfg.max_images]

    min_needed = 6 if cfg.split_mode == "abc" else 2
    if len(files) < min_needed:
        raise ValueError(f"split_mode='{cfg.split_mode}' cần ít nhất {min_needed} ảnh, mới có {len(files)}")

    data_dir = cfg.data_dir
    if overwrite and data_dir.exists():
        shutil.rmtree(data_dir)
    for sub in ("originals", "set_A", "set_B", "set_C"):
        (data_dir / sub).mkdir(parents=True, exist_ok=True)

    items = []
    used = set()
    for p in files:
        stem = _safe_stem(p.stem)
        base, k = stem, 1
        while stem in used:
            stem, k = f"{base}_{k}", k + 1
        used.add(stem)

        img = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
        img.save(data_dir / "originals" / f"{stem}.png")
        small, box = to_model_input(img, cfg.resolution, cfg.resize_mode)
        items.append({"stem": stem, "source": str(p), "orig_size": list(img.size), "box": list(box), "_img": small})

    if cfg.split_mode == "abc":
        n_a, n_b, n_c = split_sizes(len(items), cfg.n_a, cfg.n_b, cfg.n_c)
        set_a, set_b, set_c = items[:n_a], items[n_a : n_a + n_b], items[n_a + n_b : n_a + n_b + n_c]
    else:
        set_a = set_b = items
        set_c = []

    # Luôn lưu PNG: code gốc giữ nguyên đuôi file khi lưu ảnh nhiễu, JPEG sẽ phá nhiễu.
    for folder, subset in ((cfg.set_a, set_a), (cfg.set_b, set_b), (cfg.set_c, set_c)):
        for it in subset:
            it["_img"].save(folder / f"{it['stem']}.png")

    manifest = {
        "resolution": cfg.resolution,
        "resize_mode": cfg.resize_mode,
        "split_mode": cfg.split_mode,
        "set_A": [it["stem"] for it in set_a],
        "set_B": [it["stem"] for it in set_b],
        "set_C": [it["stem"] for it in set_c],
        "images": {it["stem"]: {k: v for k, v in it.items() if not k.startswith("_")} for it in items},
    }
    (data_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(
        f">>> {len(items)} tranh | A (train surrogate): {len(set_a)} | B (được bảo vệ): {len(set_b)}"
        f" | C (test giữ riêng): {len(set_c)}"
    )
    return manifest


def split_sizes(n: int, n_a: int, n_b: int, n_c: int):
    """Dùng đúng số lượng mong muốn nếu đủ ảnh, nếu không thì chia theo tỉ lệ (tối thiểu 2 mỗi tập)."""
    if n >= n_a + n_b + n_c:
        return n_a, n_b, n_c
    total = n_a + n_b + n_c
    a = max(2, round(n * n_a / total))
    b = max(2, round(n * n_b / total))
    return a, b, max(2, n - a - b)


def load_manifest(cfg: ArtGuardConfig) -> Dict:
    return json.loads((cfg.data_dir / "manifest.json").read_text())


# ---------------------------------------------------------------------------
# Kết quả của script gốc: <attack_dir>/noise-ckpt/<step>/<step>_noise_<tên ảnh>
# ---------------------------------------------------------------------------
def latest_noise_dir(attack_dir) -> Path:
    root = Path(attack_dir) / "noise-ckpt"
    steps = sorted((int(d.name), d) for d in root.iterdir() if d.is_dir() and d.name.isdigit()) if root.exists() else []
    if not steps:
        raise FileNotFoundError(f"Chưa có ảnh nhiễu trong {root}. Bước tấn công đã chạy xong chưa?")
    return steps[-1][1]


def noise_file_to_stem(path: Path) -> str:
    name = Path(path).name
    return Path(name.split("_noise_", 1)[1] if "_noise_" in name else name).stem


def collect_protected(noise_dir, out_dir) -> Path:
    """Copy ảnh nhiễu 512px về tên gốc (<stem>.png) để dễ so sánh và train DreamBooth."""
    out = Path(out_dir)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for p in list_images(noise_dir):
        shutil.copy2(p, out / f"{noise_file_to_stem(p)}.png")
    return out


def export_full_resolution(cfg: ArtGuardConfig, protected_512_dir, out_dir) -> Path:
    """Cộng nhiễu (đã phóng to) vào tranh gốc ở độ phân giải gốc.

    delta = protected_512 - clean_512, phóng delta về kích thước vùng gốc rồi cộng vào.
    Lưu ý: nhiễu bị nội suy nên hiệu quả có thể giảm so với bản 512px - nên đánh giá lại
    (xem notebook, phần robustness) nếu dùng bản full-res để đăng.
    """
    manifest = load_manifest(cfg)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for p in list_images(protected_512_dir):
        stem = p.stem
        info = manifest["images"].get(stem)
        if info is None:
            continue
        clean_small = np.asarray(Image.open(cfg.set_b / f"{stem}.png").convert("RGB"), dtype=np.float32)
        prot_small = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32)
        delta = prot_small - clean_small  # đơn vị pixel [-255, 255]

        orig = np.asarray(Image.open(cfg.data_dir / "originals" / f"{stem}.png").convert("RGB"), dtype=np.float32)
        l, t, r, b = info["box"]
        big = np.stack(
            [np.asarray(Image.fromarray(delta[..., c], mode="F").resize((r - l, b - t), Image.BICUBIC)) for c in range(3)],
            axis=-1,
        )
        eps_px = cfg.pgd_eps * 127.5 + 1
        big = np.clip(big, -eps_px, eps_px)  # bicubic có thể vượt ngân sách -> kẹp lại
        result = orig.copy()
        result[t:b, l:r] += big
        Image.fromarray(np.clip(np.rint(result), 0, 255).astype(np.uint8)).save(out / f"{stem}_protected.png")
    print(f">>> Đã xuất tranh full-res đã bảo vệ vào {out}")
    return out
