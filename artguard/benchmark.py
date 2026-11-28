"""Benchmark: chứng minh (1) nhiễu khó thấy và (2) máy không sao chép được phong cách.

Ba "mô hình" được so sánh, cùng prompt, cùng số ảnh:
  * SD gốc          : Stable Diffusion chưa train gì (mức "không học được gì")
  * Sao chép SẠCH   : DreamBooth train trên tranh sạch (kẻ sao chép thành công)
  * Sao chép BẢO VỆ : DreamBooth train trên tranh đã thêm nhiễu

Chỉ số chính - TỈ LỆ NHẬN DIỆN PHONG CÁCH: một "giám khảo" (CLIP + hồi quy logistic) được
train để phân biệt tranh thật của hoạ sĩ với tranh của các hoạ sĩ khác, rồi chấm ảnh sinh ra:
"bao nhiêu % ảnh trông như do hoạ sĩ này vẽ?". Giám khảo không bao giờ thấy tranh tập A/B/C.

ĐIỂM BẢO VỆ = (tỉ lệ_SẠCH - tỉ lệ_BẢO VỆ) / (tỉ lệ_SẠCH - tỉ lệ_SD gốc)
  100% -> kẻ sao chép không học thêm được gì so với SD gốc;   0% -> nhiễu vô tác dụng.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .data import list_images
from .metrics import ClipScorer, _brisque, _content_prompt, perturbation_metrics


def _all_images(root) -> List[Path]:
    root = Path(root)
    return sorted(p for d in [root, *[x for x in root.rglob("*") if x.is_dir()]] for p in list_images(d))


# ---------------------------------------------------------------------------
# Giám khảo nhận diện phong cách
# ---------------------------------------------------------------------------
class StyleJudge:
    def __init__(self, scorer: ClipScorer):
        self.scorer = scorer
        self.clf = None
        self.report: Dict = {}

    def fit(self, pos: List[Path], neg: List[Path], holdout_pos: Optional[List[Path]] = None) -> Dict:
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import cross_val_score

        if len(pos) < 4 or len(neg) < 4:
            raise ValueError(f"Cần >= 4 ảnh dương và âm để train giám khảo (có {len(pos)} / {len(neg)})")
        X = np.concatenate([self.scorer.image_emb(pos), self.scorer.image_emb(neg)])
        y = np.array([1] * len(pos) + [0] * len(neg))
        self.clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000)
        folds = int(min(5, len(pos), len(neg)))
        cv = cross_val_score(self.clf, X, y, cv=folds, scoring="balanced_accuracy")
        self.clf.fit(X, y)
        self.report = {"n_pos": len(pos), "n_neg": len(neg), "cv_balanced_acc": float(cv.mean())}
        if holdout_pos:
            self.report["recall_on_set_C"] = self.rate(holdout_pos)
        msg = f"Giám khảo: độ chính xác (cross-val) = {self.report['cv_balanced_acc']:.1%}"
        if holdout_pos:
            msg += f" | nhận đúng {self.report['recall_on_set_C']:.1%} tranh thật ở tập C"
        print(msg)
        return self.report

    def rate(self, paths: List[Path]) -> float:
        """Tỉ lệ ảnh được giám khảo cho là của hoạ sĩ."""
        return float((self.clf.predict_proba(self.scorer.image_emb(paths))[:, 1] > 0.5).mean())


def build_judge(cfg, scorer: ClipScorer) -> StyleJudge:
    """WikiArt: dương = tranh khác của hoạ sĩ (judge_pos). Tranh của bạn: dương = A + C (không dùng B)."""
    neg = list_images(cfg.judge_neg_dir)
    if cfg.data_source == "wikiart":
        pos = list_images(cfg.wikiart_dir / "judge_pos")
        holdout = list_images(cfg.set_c) or None
    else:
        pos = list_images(cfg.set_a) + list_images(cfg.set_c)
        holdout = None
    judge = StyleJudge(scorer)
    judge.fit(pos, neg, holdout)
    return judge


# ---------------------------------------------------------------------------
# Chấm một bộ ảnh sinh
# ---------------------------------------------------------------------------
def score_generations(gen_root, judge: StyleJudge, ref_dir, prompts: List[str]) -> Dict:
    scorer = judge.scorer
    paths = _all_images(gen_root)
    if not paths:
        raise FileNotFoundError(f"Không có ảnh sinh trong {gen_root}")
    emb = scorer.image_emb(paths)
    ref = scorer.image_emb(list_images(ref_dir))
    centroid = ref.mean(0) / np.linalg.norm(ref.mean(0))
    # độ khớp nội dung: so mỗi ảnh với prompt (bỏ cụm "sks") của thư mục chứa nó
    from .generate import norm_prompt

    text_of = {norm_prompt(p): _content_prompt(p) for p in prompts}
    texts = [text_of.get(p.parent.name, "a portrait painting") for p in paths]
    uniq = sorted(set(texts))
    temb = dict(zip(uniq, scorer.text_emb(uniq)))
    prompt_score = float(np.mean([e @ temb[t] for e, t in zip(emb, texts)]))
    return {
        "n_images": len(paths),
        "style_rate": judge.rate(paths),
        "style_sim_C": float((emb @ centroid).mean()),
        "prompt_score": prompt_score,
        "brisque": _brisque(paths[:64]),
    }


def visibility_verdict(p: Dict) -> str:
    """3 mức theo LPIPS (độ khác biệt cảm nhận), kèm điều kiện PSNR/SSIM. Ngưỡng tham khảo, không phải chuẩn."""
    lp = p.get("lpips")
    if p["psnr"] < 30 or p["ssim"] < 0.85 or (lp is not None and lp > 0.2):
        return "DỄ THẤY: nhiễu lộ rõ bằng mắt -> nên giảm pgd_eps"
    if lp is not None and lp > 0.1:
        return ("THẤY ĐƯỢC KHI SOI KỸ: nhìn tổng thể khó nhận ra, soi gần vùng nền phẳng có thể thấy hạt nhiễu "
                "(LPIPS 0.10-0.20). Giảm pgd_eps nếu cần vô hình hơn - xem phần quét eps")
    return "KHÓ THẤY: nhiễu gần như không nhận ra bằng mắt (PSNR>=30, SSIM>=0.85, LPIPS<=0.10)"


def protection_score(clean_rate: float, defended_rate: float, base_rate: float) -> Optional[float]:
    gap = clean_rate - base_rate
    if gap <= 0.05:  # kẻ sao chép trên tranh sạch không học được gì -> thí nghiệm không kết luận được
        return None
    return float((clean_rate - defended_rate) / gap)


# ---------------------------------------------------------------------------
# Benchmark tổng
# ---------------------------------------------------------------------------
LABELS = {
    "sd_base": "SD gốc (chưa train)",
    "clean": "Sao chép tranh SẠCH",
}


def run(cfg, gen_dirs: Dict[str, Path], protected_512=None, save_name: str = "benchmark") -> Dict:
    """gen_dirs: {'sd_base': ..., 'clean': ..., '<tên phương pháp>': ...}. In bảng + lưu json/csv/md."""
    scorer = ClipScorer(cfg.clip_model)
    judge = build_judge(cfg, scorer)
    ref_dir = cfg.set_c if list_images(cfg.set_c) else cfg.set_b
    if ref_dir == cfg.set_b:
        print("!!! Không có tập C -> so phong cách với tập B (lạc quan hơn thực tế).")

    rows = {name: score_generations(d, judge, ref_dir, cfg.inference_prompts) for name, d in gen_dirs.items()}
    result: Dict = {"artist": cfg.wikiart_artist if cfg.data_source == "wikiart" else cfg.input_dir,
                    "attack": cfg.attack_name, "pgd_eps": cfg.pgd_eps, "judge": judge.report, "models": rows}

    if protected_512 is not None:
        result["perturbation"] = perturbation_metrics(cfg.set_b, protected_512)["mean"]
    if "clean" in rows and "sd_base" in rows:
        for name, r in rows.items():
            if name not in ("clean", "sd_base"):
                r["protection_score"] = protection_score(
                    rows["clean"]["style_rate"], r["style_rate"], rows["sd_base"]["style_rate"]
                )

    _print_and_save(cfg, result, save_name)
    return result


def _print_and_save(cfg, result: Dict, save_name: str) -> None:
    import pandas as pd

    lines = []
    if "perturbation" in result:
        p = result["perturbation"]
        lines.append("## (1) Nhiễu có khó thấy không? (tranh sạch vs tranh đã bảo vệ, tập B)")
        lines.append(
            f"PSNR = {p['psnr']:.2f} dB | SSIM = {p['ssim']:.4f} | "
            f"LPIPS = {p.get('lpips', float('nan')):.4f} | L∞ = {p['linf']:.0f}/255"
        )
        lines.append(f"=> {visibility_verdict(p)}")
        lines.append("")

    table = []
    for name, r in result["models"].items():
        ps = r.get("protection_score")
        table.append({
            "Mô hình": LABELS.get(name, f"Sao chép tranh BẢO VỆ ({name})"),
            "Nhận diện phong cách ↓": f"{r['style_rate']:.0%}",
            "Giống tranh thật (CLIP, tập C) ↓": round(r["style_sim_C"], 4),
            "Khớp prompt ↓": round(r["prompt_score"], 4),
            "BRISQUE (chất lượng kém) ↑": None if r["brisque"] is None else round(r["brisque"], 2),
            "Điểm bảo vệ ↑": "-" if name in ("clean", "sd_base") else ("n/a" if ps is None else f"{ps:.0%}"),
            "Số ảnh": r["n_images"],
        })
    df = pd.DataFrame(table)

    lines.append("## (2) Máy có sao chép được phong cách không?")
    lines.append(df.to_markdown(index=False) if _has_tabulate() else df.to_string(index=False))
    lines.append("")
    lines.append(
        f"Giám khảo: cross-val {result['judge']['cv_balanced_acc']:.0%}"
        + (f", nhận đúng {result['judge']['recall_on_set_C']:.0%} tranh thật ở tập C" if "recall_on_set_C" in result["judge"] else "")
    )
    for name, r in result["models"].items():
        ps = r.get("protection_score")
        if name in ("clean", "sd_base"):
            continue
        if ps is None:
            verdict = "KHÔNG KẾT LUẬN ĐƯỢC: train trên tranh sạch cũng không bắt chước được (tăng db_steps / đổi hoạ sĩ)."
        elif ps >= 0.7:
            verdict = f"BẢO VỆ THÀNH CÔNG ({ps:.0%}): kẻ sao chép gần như không học được phong cách."
        elif ps >= 0.3:
            verdict = f"BẢO VỆ MỘT PHẦN ({ps:.0%}): phong cách bị suy giảm rõ nhưng chưa mất hẳn."
        else:
            verdict = f"BẢO VỆ YẾU ({ps:.0%}): hãy tăng pgd_eps hoặc attack_steps."
        lines.append(f"=> [{name}] {verdict}")

    text = "\n".join(lines)
    print(text)
    out = cfg.exp_dir / save_name
    out.parent.mkdir(parents=True, exist_ok=True)
    Path(f"{out}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    Path(f"{out}.md").write_text(text)
    df.to_csv(f"{out}.csv", index=False)
    print(f"\n>>> Đã lưu {out}.json / .md / .csv")
    result["table"] = df


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401

        return True
    except ImportError:
        return False
