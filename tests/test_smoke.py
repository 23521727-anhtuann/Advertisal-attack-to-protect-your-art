"""Kiểm thử nhanh trên CPU (không cần GPU / Stable Diffusion).

    pytest -q tests/
"""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from artguard import data as D
from artguard import pipeline as P
from artguard import robustness as R
from artguard.config import ArtGuardConfig


def _make_art(folder: Path, n: int = 6):
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    sizes = [(800, 600), (600, 900), (512, 512), (1024, 700), (640, 640), (700, 500)]
    for i in range(n):
        w, h = sizes[i % len(sizes)]
        arr = rng.integers(0, 255, size=(h, w, 3), dtype=np.uint8)
        ext = ".jpg" if i % 2 else ".png"
        Image.fromarray(arr).save(folder / f"art {i}{ext}")


@pytest.fixture
def cfg(tmp_path):
    _make_art(tmp_path / "input")
    return ArtGuardConfig(
        project_dir=str(Path(__file__).resolve().parents[1]),
        work_dir=str(tmp_path / "work"),
        input_dir=str(tmp_path / "input"),
        data_source="folder",
        results_dir=str(tmp_path / "results"),
        experiment_name="test",
    )


def test_prepare_abc(cfg):
    m = P.prepare_data(cfg)  # 6 ảnh < 5+5+8 -> chia theo tỉ lệ, tối thiểu 2 mỗi tập
    assert (len(m["set_A"]), len(m["set_B"]), len(m["set_C"])) == (2, 2, 2)
    assert not set(m["set_A"]) & set(m["set_B"]) and not set(m["set_B"]) & set(m["set_C"])
    for p in D.list_images(cfg.set_b):
        im = Image.open(p)
        assert im.size == (512, 512) and p.suffix == ".png"
    assert (cfg.exp_dir / "config.json").exists()
    assert ArtGuardConfig.load(cfg.exp_dir / "config.json").experiment_name == "test"


def test_prepare_all_mode(cfg):
    cfg.split_mode = "all"
    m = P.prepare_data(cfg)
    assert m["set_A"] == m["set_B"] and len(m["set_B"]) == 6 and m["set_C"] == []


def _fake_attack_output(cfg, step=50, eps_px=6):
    """Giả lập output của script gốc: noise-ckpt/<step>/<step>_noise_<name>.png"""
    out = cfg.attack_dir / "noise-ckpt" / str(step)
    out.mkdir(parents=True)
    rng = np.random.default_rng(1)
    for p in D.list_images(cfg.set_b):
        a = np.asarray(Image.open(p), dtype=np.int16)
        noisy = np.clip(a + rng.integers(-eps_px, eps_px + 1, size=a.shape), 0, 255).astype(np.uint8)
        Image.fromarray(noisy).save(out / f"{step}_noise_{p.name}")
    (cfg.attack_dir / "noise-ckpt" / "10").mkdir()


@pytest.mark.parametrize("resize_mode", ["resize", "crop"])
def test_export_full_res(cfg, resize_mode):
    cfg.resize_mode = resize_mode
    m = P.prepare_data(cfg)
    _fake_attack_output(cfg)
    assert D.latest_noise_dir(cfg.attack_dir).name == "50"
    small = P.export_protected(cfg)
    assert sorted(p.stem for p in D.list_images(small)) == sorted(m["set_B"])
    for stem in m["set_B"]:
        full = Image.open(P.protected_dir(cfg) / "full_res" / f"{stem}_protected.png")
        orig = Image.open(cfg.data_dir / "originals" / f"{stem}.png")
        assert full.size == orig.size
        d = np.abs(np.asarray(full, dtype=np.int16) - np.asarray(orig, dtype=np.int16))
        assert 0 < d.max() <= cfg.pgd_eps * 127.5 + 2


def test_perturbation_metrics(cfg):
    from artguard.metrics import perturbation_metrics

    P.prepare_data(cfg)
    _fake_attack_output(cfg, eps_px=6)
    small = P.export_protected(cfg, full_res=False)
    res = perturbation_metrics(cfg.set_b, small, use_lpips=False)
    assert res["mean"]["linf"] <= 6 and 25 < res["mean"]["psnr"] < 60


def test_split_sizes():
    from artguard.data import split_sizes

    assert split_sizes(30, 5, 5, 8) == (5, 5, 8)
    assert sum(split_sizes(10, 5, 5, 8)) == 10


def test_robustness_variants(cfg, tmp_path):
    P.prepare_data(cfg)
    for name in R.TRANSFORMS:
        out = R.make_variant(cfg.set_b, tmp_path / name, name)
        assert len(D.list_images(out)) == 2


def test_commands_dry_run(cfg, capsys):
    """Kiểm tra lệnh gọi script gốc được dựng đúng (không chạy)."""
    P.prepare_data(cfg)
    for method in ["aspl", "aspl_lora", "e_aspl"]:
        cfg.method = method
        P.run_attack(cfg, dry_run=True)
    cfg.method, cfg.targeted = "aspl", True
    P.run_attack(cfg, dry_run=True)
    cfg.targeted = False
    P.train_dreambooth(cfg, cfg.set_b, P.clean_db_dir(cfg), tag="clean", dry_run=True)
    cfg.method = "aspl_lora"
    P.train_dreambooth(cfg, cfg.set_b, P.clean_db_dir(cfg), tag="clean", dry_run=True)
    out = capsys.readouterr().out
    assert "attacks/aspl.py" in out and "attacks/aspl_lora.py" in out and "ensemble_aspl.py" in out
    assert "--target_image_path=" in out and "train_dreambooth.py" in out and "train_dreambooth_lora.py" in out
    assert "--inference_prompts=" in out and "artguard.generate" in out


def test_generated_dir_layout(tmp_path):
    db = tmp_path / "db"
    (db / "checkpoint-500" / "dreambooth" / "a_painting").mkdir(parents=True)
    (db / "checkpoint-1000" / "dreambooth" / "a_painting").mkdir(parents=True)
    (db / "checkpoint-1000" / "unet").mkdir()
    (db / "checkpoint-1000" / "model_index.json").write_text("{}")
    assert P.generated_dir(db) == db / "checkpoint-1000" / "dreambooth"
    P.strip_checkpoint_weights(db)
    assert not (db / "checkpoint-1000" / "unet").exists()
    assert (db / "checkpoint-1000" / "dreambooth").exists()


def test_validate():
    with pytest.raises(ValueError):
        ArtGuardConfig(method="nope").validate()
    with pytest.raises(ValueError):
        ArtGuardConfig(instance_prompt="a painting").validate()


def test_protection_score():
    from artguard.benchmark import protection_score

    assert protection_score(0.9, 0.1, 0.1) == pytest.approx(1.0)
    assert protection_score(0.9, 0.9, 0.1) == pytest.approx(0.0)
    assert protection_score(0.12, 0.1, 0.1) is None  # baseline không học được gì


def test_wikiart_mode_paths(tmp_path):
    c = ArtGuardConfig(work_dir=str(tmp_path), wikiart_artist="egon-schiele")
    assert c.source_dir == tmp_path / "wikiart" / "egon-schiele_portrait" / "main"
    assert c.judge_neg_dir.name == "judge_neg"
    c.tag = "_eps0.03"
    assert c.attack_name == "aspl_eps0.03"
