"""Các bước cấp cao: mỗi cell trong notebook gọi đúng MỘT hàm ở đây.

    setup(cfg)        cài thư viện, clone repo gốc, tải Stable Diffusion
    get_data(cfg)     tải tranh (WikiArt hoặc thư mục của bạn) -> tập A / B / C
    protect(cfg)      thêm nhiễu bảo vệ vào tập B (thuật toán của Anti-DreamBooth)
    copy_style(cfg)   giả lập kẻ sao chép: SD gốc, DreamBooth trên tranh sạch, trên tranh đã bảo vệ
    benchmark(cfg)    bảng kết quả + biểu đồ + kết luận
    robustness(cfg)   (tuỳ chọn) kẻ sao chép nén JPEG / làm mờ tranh trước khi train
    eps_sweep(cfg)    (tuỳ chọn) quét độ mạnh nhiễu: khó thấy <-> bảo vệ tốt
    save(cfg)         lưu kết quả lên Google Drive
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Dict, List, Optional

from . import benchmark as B
from . import env, viz
from . import pipeline as P
from . import wikiart
from .config import ArtGuardConfig
from .data import list_images

# ---------------------------------------------------------------------------


def _fig_dir(cfg: ArtGuardConfig) -> Path:
    """Mọi hình vẽ được lưu PNG ở đây (được copy lên Drive ở bước save)."""
    return cfg.exp_dir / "figures"


def setup(cfg: ArtGuardConfig, install: bool = True) -> None:
    env.check_gpu()
    env.setup_all(cfg, install=install)


def get_data(cfg: ArtGuardConfig, show: bool = True) -> Dict:
    cfg.validate()
    if cfg.data_source == "wikiart":
        wikiart.download(cfg.wikiart_artist, cfg.wikiart_dir, genre=cfg.wikiart_genre,
                         n_main=cfg.n_a + cfg.n_b + cfg.n_c, seed=cfg.seed)
    else:
        # tranh của bạn vẫn cần tranh của hoạ sĩ khác để train giám khảo
        wikiart.download(None, cfg.judge_neg_dir.parent, genre=cfg.wikiart_genre, seed=cfg.seed)
    manifest = P.prepare_data(cfg)
    if show:
        fig = _fig_dir(cfg)
        viz.show_folder(cfg.set_a, "Tập A: tranh sạch, dùng để train mô hình surrogate", save_to=fig / "1_set_A.png")
        viz.show_folder(cfg.set_b, "Tập B: tranh sẽ được bảo vệ (kẻ sao chép lấy tập này)", save_to=fig / "1_set_B.png")
        viz.show_folder(cfg.set_c, "Tập C: tranh TEST giữ riêng, chỉ dùng để chấm điểm", save_to=fig / "1_set_C.png")
    return manifest


def protect(cfg: ArtGuardConfig, show: bool = True) -> Path:
    P.run_attack(cfg)
    prot = P.export_protected(cfg, full_res=True)
    if show:
        viz.show_clean_vs_protected(cfg.set_b, prot, save_to=_fig_dir(cfg) / f"2_clean_vs_protected_{cfg.attack_name}.png")
        from .metrics import perturbation_metrics

        m = perturbation_metrics(cfg.set_b, prot)["mean"]
        print(f"PSNR={m['psnr']:.2f}dB  SSIM={m['ssim']:.4f}  LPIPS={m['lpips']:.4f}  L∞={m['linf']:.0f}/255")
    return prot


# ---------------------------------------------------------------------------
# Giả lập kẻ sao chép
# ---------------------------------------------------------------------------
def _signature(cfg: ArtGuardConfig, kind: str) -> Dict:
    sig = {
        "kind": kind,
        "model": (cfg.base_model_dir / "SOURCE.txt").read_text() if (cfg.base_model_dir / "SOURCE.txt").exists() else "",
        "prompts": cfg.inference_prompts,
        "n": cfg.gen_images_per_prompt,
        "steps": cfg.gen_steps,
        "seed": cfg.seed,
        "lora": cfg.is_lora,
    }
    if kind == "clean":
        sig.update(
            data=sorted(p.name for p in list_images(cfg.set_b)),
            db=[cfg.db_steps, cfg.db_lr, cfg.db_lora_lr, cfg.instance_prompt, cfg.class_prompt, cfg.num_class_images],
        )
    return sig


def _cached(out_dir: Path, sig: Dict) -> Optional[Path]:
    f = out_dir / "artguard_params.json"
    if f.exists() and json.loads(f.read_text()) == sig:
        try:
            return P.generated_dir(out_dir)
        except FileNotFoundError:
            return None
    return None


def _mark(out_dir: Path, sig: Dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "artguard_params.json").write_text(json.dumps(sig))


def _sd_base(cfg: ArtGuardConfig) -> Path:
    out = cfg.exp_dir / "sd_base"
    sig = _signature(cfg, "sd_base")
    gen = _cached(out, sig)
    if gen:
        print(f">>> Dùng lại ảnh SD gốc: {gen}")
        return gen
    gen = out / "checkpoint-final" / "dreambooth"
    P.generate(cfg, cfg.base_model_dir, gen, legacy=cfg.is_lora, tag="sd_base")
    _mark(out, sig)
    return gen


def _clean(cfg: ArtGuardConfig) -> Path:
    out = P.clean_db_dir(cfg)
    sig = _signature(cfg, "clean")
    gen = _cached(out, sig)
    if gen:
        print(f">>> Dùng lại kết quả DreamBooth trên tranh sạch: {gen}")
        return gen
    gen = P.train_dreambooth(cfg, cfg.set_b, out, tag="clean")
    _mark(out, sig)
    return gen


def copy_style(cfg: ArtGuardConfig, protected_dir: Optional[Path] = None) -> Dict[str, Path]:
    """Ba kịch bản cho kẻ sao chép. SD gốc và tranh sạch được lưu cache, chạy lại không tốn thời gian."""
    prot = protected_dir or (P.protected_dir(cfg) / "512")
    gens = {"sd_base": _sd_base(cfg), "clean": _clean(cfg)}
    gens[cfg.attack_name] = P.train_dreambooth(cfg, prot, P.defended_db_dir(cfg), tag=cfg.attack_name)
    _save_gens(cfg, gens)
    return gens


def _gens_file(cfg):
    return cfg.exp_dir / "generations.json"


def _save_gens(cfg, gens: Dict[str, Path]) -> None:
    f = _gens_file(cfg)
    old = json.loads(f.read_text()) if f.exists() else {}
    old.update({k: str(v) for k, v in gens.items()})
    f.write_text(json.dumps(old, indent=2))


def _load_gens(cfg) -> Dict[str, Path]:
    return {k: Path(v) for k, v in json.loads(_gens_file(cfg).read_text()).items()}


# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------
def benchmark(cfg: ArtGuardConfig, names: Optional[List[str]] = None, show: bool = True, save_name: str = "benchmark") -> Dict:
    gens = _load_gens(cfg)
    names = names or ["sd_base", "clean", cfg.attack_name]
    gens = {k: gens[k] for k in names if k in gens}
    prot = P.protected_dir(cfg) / "512"
    result = B.run(cfg, gens, prot if prot.exists() else None, save_name=save_name)
    if show:
        labels = [B.LABELS.get(k, f"BẢO VỆ ({k})") for k in gens]
        fig = _fig_dir(cfg) / f"3_{save_name}"
        viz.show_generation_comparison(list(gens.values()), labels, n=4, prompts=cfg.inference_prompts, save_dir=fig)
        viz.plot_style_rates(result, save_to=fig / "style_rate.png")
    return result


def robustness(cfg: ArtGuardConfig, transform: str = "jpeg75") -> Dict:
    from . import robustness as R

    prot = P.protected_dir(cfg) / "512"
    variant = R.make_variant(prot, P.protected_dir(cfg) / transform, transform)
    name = f"{cfg.attack_name}+{transform}"
    gen = P.train_dreambooth(cfg, variant, P.defended_db_dir(cfg, f"_{transform}"), tag=name)
    _save_gens(cfg, {name: gen})
    return benchmark(cfg, names=["sd_base", "clean", cfg.attack_name, name], save_name=f"benchmark_{transform}")


def eps_sweep(cfg: ArtGuardConfig, eps_list=(0.02, 0.03, 0.05)) -> List[Dict]:
    """Mỗi mức nhiễu: tấn công + DreamBooth + benchmark (~1 giờ/mức trên A100)."""
    rows = []
    for eps in eps_list:
        c = copy.deepcopy(cfg)
        c.pgd_eps, c.tag = eps, f"_eps{eps:g}"
        print(f"\n================ pgd_eps = {eps} ================")
        protect(c, show=False)
        copy_style(c)
        r = benchmark(c, show=False, save_name=f"benchmark_eps{eps:g}")
        rows.append({"eps": eps, **r["perturbation"], **r["models"][c.attack_name]})
    viz.plot_tradeoff(rows, save_to=_fig_dir(cfg) / "4_eps_tradeoff.png")
    (cfg.exp_dir / "eps_sweep.json").write_text(json.dumps(rows, indent=2))
    return rows


def _ensure_figures(cfg: ArtGuardConfig) -> None:
    """Vẽ bù các hình còn thiếu (vd. khi bước trước chạy bằng phiên bản code cũ chưa lưu hình)."""
    fig = _fig_dir(cfg)
    prot = P.protected_dir(cfg) / "512"
    if not (fig / f"2_clean_vs_protected_{cfg.attack_name}.png").exists() and prot.exists():
        viz.show_clean_vs_protected(cfg.set_b, prot, save_to=fig / f"2_clean_vs_protected_{cfg.attack_name}.png")
    if not (fig / "1_set_B.png").exists() and cfg.set_b.exists():
        viz.show_folder(cfg.set_b, "Tập B: tranh được bảo vệ", save_to=fig / "1_set_B.png")


def report(cfg: ArtGuardConfig, author: str = "") -> Optional[Path]:
    """Tạo <exp_dir>/report.pdf từ số liệu và hình thật của thí nghiệm."""
    from .report import build_report

    if not (cfg.exp_dir / "benchmark.json").exists():
        print("(Chưa có benchmark -> bỏ qua báo cáo PDF. Chạy cell 7 trước.)")
        return None
    _ensure_figures(cfg)
    return build_report(cfg, author=author)


def save(cfg: ArtGuardConfig, make_report: bool = True, author: str = "") -> Path:
    if make_report:
        try:
            report(cfg, author=author)
        except Exception as e:  # báo cáo lỗi không được làm hỏng việc lưu kết quả
            print(f"!!! Không tạo được báo cáo PDF: {e}")
    dst = P.sync_to_drive(cfg)
    if (dst / "report.pdf").exists():
        print(f"Báo cáo PDF: {dst / 'report.pdf'}")
    print(f"Tranh đã bảo vệ để đăng (PNG, đừng nén JPEG): {dst / f'protected_{cfg.attack_name}' / 'full_res'}")
    return dst
