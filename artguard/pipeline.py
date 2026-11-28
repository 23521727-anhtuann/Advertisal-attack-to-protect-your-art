"""Điều phối toàn bộ quy trình bằng cách gọi lại các script của repo Anti-DreamBooth gốc.

Quy trình đầy đủ (mỗi bước là một hàm, notebook gọi lần lượt):

    1. prepare_data          tranh gốc -> set_A / set_B (512px, PNG)
    2. run_attack            ASPL / FSMG / E-ASPL / ASPL-LoRA (script gốc) -> tranh có nhiễu
    3. export_protected      gom ảnh nhiễu + xuất bản full-res
    4. train_dreambooth      giả lập kẻ tấn công: fine-tune DreamBooth trên tranh sạch / tranh đã bảo vệ
    5. evaluate              so sánh định lượng (xem metrics.py)
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import List, Optional

from . import data as D
from .config import ATTACK_SCRIPTS, ArtGuardConfig
from .env import legacy_env
from .runner import run

PY = sys.executable

# Các dòng thông báo vô hại của diffusers/transformers lặp lại rất nhiều lần
QUIET_PATTERNS = (
    "FutureWarning",
    "warnings.warn",
    "_register_pytree_node",
    "should be kept in float32",
    "was not found in config",
    "Values will be initialized to default",
    "All model checkpoint weights were used",
    "All the weights of",
    "If your task is similar to the task",
    "Instantiating ",
    "Loaded ",
    "Flax classes are deprecated",
    "absl::InitializeLog",
    "oneDNN custom operations",
    "cudart_stub",
    "You are using a model of type",
)


def _launch(cfg: ArtGuardConfig, script: str) -> List[str]:
    """Lệnh chạy một script gốc qua lớp vá tương thích artguard.launch."""
    return [PY, "-m", "artguard.launch", str(cfg.upstream_dir / script)]


def _run(cfg: ArtGuardConfig, cmd, log_name: str, legacy: bool = False, dry_run: bool = False):
    return run(
        cmd,
        cwd=cfg.project_dir,
        extra_env=legacy_env(cfg) if legacy else None,
        log_file=cfg.exp_dir / "logs" / f"{log_name}.log",
        dry_run=dry_run,
        # chỉ ẩn khỏi màn hình; file log trong logs/ vẫn giữ đầy đủ
        quiet_patterns=QUIET_PATTERNS,
    )


def _target_image(cfg: ArtGuardConfig) -> str:
    return cfg.target_image or str(cfg.upstream_dir / "data" / "target.jpg")


# ---------------------------------------------------------------------------
# 1. Dữ liệu
# ---------------------------------------------------------------------------
def prepare_data(cfg: ArtGuardConfig, input_dir: Optional[str] = None):
    cfg.validate()
    cfg.exp_dir.mkdir(parents=True, exist_ok=True)
    cfg.save(cfg.exp_dir / "config.json")
    return D.prepare_dataset(cfg, input_dir or str(cfg.source_dir))


# ---------------------------------------------------------------------------
# 2. Tấn công đối kháng (bảo vệ tranh)
# ---------------------------------------------------------------------------
def _common_aspl_args(cfg: ArtGuardConfig, model: str, lr: float) -> List[str]:
    args = [
        f"--pretrained_model_name_or_path={model}",
        f"--instance_data_dir_for_train={cfg.set_a}",
        f"--instance_data_dir_for_adversarial={cfg.set_b}",
        f"--instance_prompt={cfg.instance_prompt}",
        f"--class_data_dir={cfg.class_dir}",
        f"--num_class_images={cfg.num_class_images}",
        f"--class_prompt={cfg.class_prompt}",
        f"--output_dir={cfg.attack_dir}",
        "--center_crop",
        "--with_prior_preservation",  # bắt buộc: train_one_epoch của code gốc luôn dùng class images
        "--prior_loss_weight=1.0",
        f"--resolution={cfg.resolution}",
        "--train_text_encoder",
        "--train_batch_size=1",
        f"--max_train_steps={cfg.attack_steps}",
        f"--max_f_train_steps={cfg.attack_f_steps}",
        f"--max_adv_train_steps={cfg.attack_adv_steps}",
        f"--checkpointing_iterations={cfg.attack_ckpt_every}",
        f"--learning_rate={lr}",
        f"--pgd_alpha={cfg.pgd_alpha}",
        f"--pgd_eps={cfg.pgd_eps}",
        "--mixed_precision=bf16",
        f"--seed={cfg.seed}",
    ]
    if cfg.targeted:
        args.append(f"--target_image_path={_target_image(cfg)}")
    return args


def run_attack(cfg: ArtGuardConfig, dry_run: bool = False) -> Path:
    """Chạy thuật toán bảo vệ đã chọn; trả về thư mục ảnh nhiễu của checkpoint cuối."""
    cfg.validate()
    if cfg.attack_dir.exists() and not dry_run:
        shutil.rmtree(cfg.attack_dir)
    cfg.attack_dir.mkdir(parents=True, exist_ok=True)
    script = ATTACK_SCRIPTS[cfg.method]
    base = str(cfg.base_model_dir)

    if cfg.method == "aspl":
        cmd = _launch(cfg, script) + _common_aspl_args(cfg, base, cfg.attack_lr)
        _run(cfg, cmd, f"attack_{cfg.attack_name}", dry_run=dry_run)

    elif cfg.method == "aspl_lora":
        cmd = _launch(cfg, script) + _common_aspl_args(cfg, base, cfg.db_lora_lr) + [f"--rank={cfg.lora_rank}"]
        _run(cfg, cmd, f"attack_{cfg.attack_name}", legacy=True, dry_run=dry_run)

    elif cfg.method == "e_aspl":
        models = ",".join(str(cfg.models_dir / m.replace("/", "__")) for m in cfg.ensemble_models)
        cmd = _launch(cfg, script) + _common_aspl_args(cfg, models, cfg.attack_lr)
        _run(cfg, cmd, f"attack_{cfg.attack_name}", dry_run=dry_run)

    elif cfg.method == "fsmg":
        # FSMG cần một mô hình DreamBooth tham chiếu đã train trên tranh sạch (set_A)
        ref_dir = cfg.exp_dir / "fsmg_reference"
        ref_ckpt = ref_dir / f"checkpoint-{cfg.db_steps}"
        if not (ref_ckpt / "model_index.json").exists():
            train_dreambooth(cfg, cfg.set_a, ref_dir, tag="fsmg_reference", dry_run=dry_run, cleanup=False)
        cmd = _launch(cfg, script) + [
            f"--pretrained_model_name_or_path={ref_ckpt}",
            "--train_text_encoder",
            f"--instance_data_dir={cfg.set_b}",
            f"--output_dir={cfg.attack_dir}",
            f"--instance_prompt={cfg.instance_prompt}",
            f"--resolution={cfg.resolution}",
            "--gradient_accumulation_steps=1",
            f"--max_train_steps={cfg.attack_steps}",
            f"--checkpointing_steps={cfg.attack_ckpt_every}",
            "--center_crop",
            f"--pgd_alpha={cfg.pgd_alpha}",
            f"--pgd_eps={cfg.pgd_eps}",
            f"--seed={cfg.seed}",
        ]
        if cfg.targeted:
            cmd.append(f"--target_image_path={_target_image(cfg)}")
        _run(cfg, cmd, f"attack_{cfg.attack_name}", dry_run=dry_run)
    else:
        raise ValueError(cfg.method)

    if dry_run:
        return cfg.attack_dir / "noise-ckpt" / str(cfg.attack_steps)
    noise_dir = D.latest_noise_dir(cfg.attack_dir)
    print(f">>> Ảnh đã bảo vệ (512px): {noise_dir}")
    return noise_dir


# ---------------------------------------------------------------------------
# 3. Xuất tranh đã bảo vệ
# ---------------------------------------------------------------------------
def protected_dir(cfg: ArtGuardConfig) -> Path:
    return cfg.exp_dir / f"protected_{cfg.attack_name}"


def export_protected(cfg: ArtGuardConfig, full_res: bool = True) -> Path:
    noise_dir = D.latest_noise_dir(cfg.attack_dir)
    out = protected_dir(cfg)
    small = D.collect_protected(noise_dir, out / "512")
    if full_res:
        D.export_full_resolution(cfg, small, out / "full_res")
    return small


# ---------------------------------------------------------------------------
# 4. DreamBooth (giả lập kẻ bắt chước phong cách)
# ---------------------------------------------------------------------------
def train_dreambooth(
    cfg: ArtGuardConfig,
    instance_dir,
    output_dir,
    tag: str,
    dry_run: bool = False,
    cleanup: bool = True,
) -> Path:
    """Fine-tune DreamBooth trên ``instance_dir``; trả về thư mục ảnh sinh ra."""
    output_dir = Path(output_dir)
    if output_dir.exists() and not dry_run:
        shutil.rmtree(output_dir)
    base = str(cfg.base_model_dir)

    if not cfg.is_lora:
        cmd = _launch(cfg, "train_dreambooth.py") + [
            f"--pretrained_model_name_or_path={base}",
            "--train_text_encoder",
            f"--instance_data_dir={instance_dir}",
            f"--class_data_dir={cfg.class_dir}",
            f"--output_dir={output_dir}",
            "--with_prior_preservation",
            "--prior_loss_weight=1.0",
            f"--instance_prompt={cfg.instance_prompt}",
            f"--class_prompt={cfg.class_prompt}",
            f"--inference_prompts={';'.join(cfg.inference_prompts)}",
            f"--resolution={cfg.resolution}",
            f"--train_batch_size={cfg.db_batch_size}",
            "--gradient_accumulation_steps=1",
            f"--learning_rate={cfg.db_lr}",
            "--lr_scheduler=constant",
            "--lr_warmup_steps=0",
            f"--num_class_images={cfg.num_class_images}",
            f"--max_train_steps={cfg.db_steps}",
            f"--checkpointing_steps={cfg.db_ckpt_every}",
            "--center_crop",
            "--mixed_precision=bf16",
            "--prior_generation_precision=bf16",
            "--sample_batch_size=8",
            f"--seed={cfg.seed}",
        ]
        _run(cfg, cmd, f"dreambooth_{tag}", dry_run=dry_run)
        if dry_run:
            return output_dir
        gen = generated_dir(output_dir)
        if cleanup:
            strip_checkpoint_weights(output_dir)
        return gen

    # ---- chế độ LoRA (diffusers 0.23.1 trong legacy_pkgs) ----
    cmd = _launch(cfg, "train_dreambooth_lora.py") + [
        f"--pretrained_model_name_or_path={base}",
        f"--instance_data_dir={instance_dir}",
        f"--class_data_dir={cfg.class_dir}",
        f"--output_dir={output_dir}",
        "--with_prior_preservation",
        "--prior_loss_weight=1.0",
        f"--instance_prompt={cfg.instance_prompt}",
        f"--class_prompt={cfg.class_prompt}",
        f"--resolution={cfg.resolution}",
        "--train_batch_size=1",
        "--gradient_accumulation_steps=1",
        f"--learning_rate={cfg.db_lora_lr}",
        "--lr_scheduler=constant",
        "--lr_warmup_steps=0",
        f"--num_class_images={cfg.num_class_images}",
        f"--max_train_steps={cfg.db_steps}",
        f"--checkpointing_steps={cfg.db_steps * 10}",  # không cần checkpoint trung gian
        "--center_crop",
        "--train_text_encoder",
        f"--rank={cfg.lora_rank}",
        "--mixed_precision=bf16",
        "--prior_generation_precision=bf16",
        f"--seed={cfg.seed}",
    ]
    _run(cfg, cmd, f"dreambooth_{tag}", legacy=True, dry_run=dry_run)
    gen = output_dir / "checkpoint-final" / "dreambooth"
    generate(cfg, base, gen, lora=output_dir, legacy=True, tag=tag, dry_run=dry_run)
    return gen


def generate(
    cfg: ArtGuardConfig,
    model,
    out_dir,
    lora=None,
    prompts: Optional[List[str]] = None,
    legacy: bool = False,
    tag: str = "custom",
    dry_run: bool = False,
) -> Path:
    cmd = [
        PY, "-m", "artguard.generate",
        f"--model={model}",
        f"--prompts={';'.join(prompts or cfg.inference_prompts)}",
        f"--out_dir={out_dir}",
        f"--n={cfg.gen_images_per_prompt}",
        f"--steps={cfg.gen_steps}",
        f"--guidance={cfg.guidance_scale}",
        f"--seed={cfg.seed}",
    ]
    if lora:
        cmd.append(f"--lora={lora}")
    _run(cfg, cmd, f"generate_{tag}", legacy=legacy, dry_run=dry_run)
    return Path(out_dir)


def generated_dir(db_output_dir) -> Path:
    """Thư mục ảnh sinh của checkpoint cuối: <db>/checkpoint-N/dreambooth (bố cục của code gốc)."""
    db_output_dir = Path(db_output_dir)
    final = db_output_dir / "checkpoint-final" / "dreambooth"
    if final.exists():
        return final
    ckpts = sorted(
        (int(p.name.split("-")[1]), p)
        for p in db_output_dir.glob("checkpoint-*")
        if p.name.split("-")[1].isdigit()
    )
    if not ckpts:
        raise FileNotFoundError(f"Không thấy checkpoint nào trong {db_output_dir}")
    return ckpts[-1][1] / "dreambooth"


def strip_checkpoint_weights(db_output_dir) -> None:
    """Xoá trọng số (~5GB/checkpoint), chỉ giữ ảnh sinh trong dreambooth/ để tiết kiệm ổ đĩa."""
    for ckpt in Path(db_output_dir).glob("checkpoint-*"):
        for sub in ckpt.iterdir():
            if sub.name != "dreambooth":
                shutil.rmtree(sub) if sub.is_dir() else sub.unlink()


def clean_db_dir(cfg: ArtGuardConfig) -> Path:
    return cfg.exp_dir / "dreambooth_clean"


def defended_db_dir(cfg: ArtGuardConfig, suffix: str = "") -> Path:
    return cfg.exp_dir / f"dreambooth_{cfg.attack_name}{suffix}"


# ---------------------------------------------------------------------------
# Tiện ích
# ---------------------------------------------------------------------------
def sync_to_drive(cfg: ArtGuardConfig) -> Path:
    """Copy kết quả nhẹ (ảnh bảo vệ, ảnh sinh, metrics, log, config) lên Google Drive."""
    dst = Path(cfg.results_dir) / cfg.experiment_name
    src = cfg.exp_dir
    skip_suffix = {".safetensors", ".bin", ".ckpt", ".pt"}
    n = 0
    for p in src.rglob("*"):
        if p.is_dir() or p.suffix in skip_suffix or "fsmg_reference" in p.parts or "/logs/runs" in str(p):
            continue
        rel = p.relative_to(src)
        (dst / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dst / rel)
        n += 1
    print(f">>> Đã copy {n} file lên {dst}")
    return dst


def summary(cfg: ArtGuardConfig) -> dict:
    out = {"experiment": cfg.experiment_name, "attack": cfg.attack_name}
    for name, path in [
        ("protected_512", protected_dir(cfg) / "512"),
        ("protected_full_res", protected_dir(cfg) / "full_res"),
        ("dreambooth_clean", clean_db_dir(cfg)),
        ("dreambooth_defended", defended_db_dir(cfg)),
    ]:
        out[name] = str(path) if path.exists() else None
    mfile = cfg.exp_dir / "benchmark.json"
    if mfile.exists():
        out["benchmark"] = json.loads(mfile.read_text())
    return out
