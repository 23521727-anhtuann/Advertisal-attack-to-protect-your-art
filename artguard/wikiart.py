"""Tải tranh từ WikiArt (dataset Hugging Face ``huggan/wikiart``) theo hoạ sĩ + thể loại.

Dataset có ~81k tranh chia thành 72 file parquet (~520MB/file). Để không phải tải hết:
  1. đọc riêng cột nhãn (artist, genre) của cả 72 file  -> vài giây
  2. chỉ tải cột ảnh của những file chứa nhiều tranh cần lấy nhất

Kết quả (mặc định trong <work_dir>/wikiart/<artist>_<genre>/):
  main/       tranh của hoạ sĩ dùng cho thí nghiệm (-> set A/B/C)
  judge_pos/  tranh KHÁC của cùng hoạ sĩ, chỉ dùng để train "giám khảo" nhận diện phong cách
  judge_neg/  tranh cùng thể loại của các hoạ sĩ khác (mẫu âm cho giám khảo)
"""

from __future__ import annotations

import io
import json
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import Image

DATASET = "huggan/wikiart"

# Một số hoạ sĩ vẽ chân dung có phong cách dễ nhận ra (tên theo WikiArt)
PORTRAIT_ARTISTS = [
    "amedeo-modigliani",
    "egon-schiele",
    "pierre-auguste-renoir",
    "john-singer-sargent",
    "rembrandt",
    "ilya-repin",
    "boris-kustodiev",
    "valentin-serov",
    "vincent-van-gogh",
    "mary-cassatt",
    "zinaida-serebriakova",
    "giovanni-boldini",
]


def _label_names() -> Tuple[List[str], List[str]]:
    from datasets import load_dataset_builder

    feat = load_dataset_builder(DATASET).info.features
    return feat["artist"].names, feat["genre"].names


def _files():
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    return fs, sorted(fs.glob(f"datasets/{DATASET}/**/*.parquet"))


def scan_labels() -> Dict:
    """Đọc cột nhãn của mọi file. Trả về {file: [(row, artist_id, genre_id), ...]}"""
    import pyarrow.parquet as pq

    fs, files = _files()

    def read(path):
        t = pq.read_table(fs.open(path), columns=["artist", "genre"])
        return path, list(enumerate(zip(t.column("artist").to_pylist(), t.column("genre").to_pylist())))

    with ThreadPoolExecutor(16) as ex:
        return {p: [(i, a, g) for i, (a, g) in rows] for p, rows in ex.map(read, files)}


def list_artists(genre: str = "portrait", top: int = 30) -> List[Tuple[str, int]]:
    """Các hoạ sĩ có nhiều tranh thuộc ``genre`` nhất."""
    artists, genres = _label_names()
    gi = genres.index(genre)
    count = defaultdict(int)
    for rows in scan_labels().values():
        for _, a, g in rows:
            if g == gi and artists[a] != "Unknown Artist":
                count[artists[a]] += 1
    return sorted(count.items(), key=lambda kv: -kv[1])[:top]


def _small(img: Image.Image, side: int = 512) -> Image.Image:
    img = img.copy()
    img.thumbnail((side, side), Image.BICUBIC)
    return img


def _good(img: Image.Image, min_side: int) -> bool:
    w, h = img.size
    return min(w, h) >= min_side and 0.5 <= w / h <= 1.6


def download(
    artist: Optional[str],
    out_dir,
    genre: str = "portrait",
    n_main: int = 18,
    n_judge_pos: int = 20,
    n_neg_artists: int = 10,
    n_neg_per_artist: int = 8,
    min_side: int = 512,
    seed: int = 0,
    overwrite: bool = False,
) -> Path:
    import pyarrow.parquet as pq

    out = Path(out_dir)
    meta_file = out / "meta.json"
    if meta_file.exists() and not overwrite:
        print(f">>> Đã có dữ liệu WikiArt tại {out}")
        return out

    artists, genres = _label_names()
    if artist is not None and artist not in artists:
        close = [a for a in artists if artist.split("-")[-1] in a]
        raise ValueError(f"Không có hoạ sĩ '{artist}' trong WikiArt. Gợi ý: {close or PORTRAIT_ARTISTS}")
    # artist=None: chỉ lấy tranh của các hoạ sĩ khác (mẫu âm cho giám khảo khi dùng tranh của bạn)
    ai, gi = (artists.index(artist) if artist else -2), genres.index(genre)
    if artist is None:
        n_main = n_judge_pos = 0
    unknown = artists.index("Unknown Artist") if "Unknown Artist" in artists else -1

    print(f">>> Quét nhãn {DATASET} ...")
    labels = scan_labels()
    # ưu tiên file có nhiều tranh của hoạ sĩ nhất
    order = sorted(labels, key=lambda p: -sum(1 for _, a, g in labels[p] if a == ai and g == gi))
    need_pos = n_main + n_judge_pos
    fs, _ = _files()

    pos: List[Image.Image] = []
    neg: Dict[int, List[Image.Image]] = defaultdict(list)
    for k, path in enumerate(order):
        rows = labels[path]
        want_pos = [i for i, a, g in rows if a == ai and g == gi]
        if not want_pos and artist is not None:
            break
        want_neg = {i: a for i, a, g in rows if g == gi and a not in (ai, unknown)}
        print(f"    tải file {k + 1} ({len(want_pos)} tranh của {artist or 'hoạ sĩ khác'}) ...", flush=True)
        col = pq.read_table(fs.open(path), columns=["image"]).column("image")
        for i in want_pos:
            img = Image.open(io.BytesIO(col[i].as_py()["bytes"])).convert("RGB")
            if _good(img, min_side):
                pos.append(img)
        for i, a in want_neg.items():
            if len(neg[a]) < n_neg_per_artist:
                img = Image.open(io.BytesIO(col[i].as_py()["bytes"])).convert("RGB")
                if _good(img, min_side // 2):
                    neg[a].append(img)
        del col
        enough_neg = sum(len(v) >= n_neg_per_artist for v in neg.values()) >= n_neg_artists
        if len(pos) >= need_pos * 1.3 and enough_neg:  # dư một chút để chọn ngẫu nhiên
            break

    if artist is not None and len(pos) < 8:
        raise RuntimeError(f"Chỉ tìm được {len(pos)} tranh {genre} đủ lớn của {artist}. Hãy chọn hoạ sĩ khác.")
    rng = random.Random(seed)
    rng.shuffle(pos)
    n_main = min(n_main, max(6, len(pos) - 6))
    main, judge_pos = pos[:n_main], pos[n_main : n_main + n_judge_pos]
    neg_artists = sorted(neg, key=lambda a: -len(neg[a]))[:n_neg_artists]

    for sub in ("main", "judge_pos", "judge_neg"):
        d = out / sub
        if d.exists():
            for f in d.iterdir():
                f.unlink()
        d.mkdir(parents=True, exist_ok=True)
    for j, img in enumerate(main):
        img.save(out / "main" / f"{artist}_{j:03d}.png")
    # giám khảo (CLIP 224px) không cần ảnh lớn -> thu nhỏ cho nhẹ
    for j, img in enumerate(judge_pos):
        _small(img).save(out / "judge_pos" / f"{artist}_{j:03d}.png")
    for a in neg_artists:
        for j, img in enumerate(neg[a]):
            _small(img).save(out / "judge_neg" / f"{artists[a]}_{j:03d}.png")

    meta = {
        "artist": artist,
        "genre": genre,
        "n_main": len(main),
        "n_judge_pos": len(judge_pos),
        "neg_artists": [artists[a] for a in neg_artists],
        "n_judge_neg": sum(len(neg[a]) for a in neg_artists),
    }
    meta_file.write_text(json.dumps(meta, indent=2))
    print(
        f">>> {artist}: {len(main)} tranh thí nghiệm, {len(judge_pos)} tranh cho giám khảo, "
        f"{meta['n_judge_neg']} tranh của {len(neg_artists)} hoạ sĩ khác"
    )
    return out
