"""Thiết lập môi trường trên Colab: GPU, thư viện, repo gốc, mô hình Stable Diffusion."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional

from .config import ArtGuardConfig
from .runner import pip_install, run

# Thư viện cho chế độ full (aspl, fsmg, e_aspl). Đã kiểm tra: các script gốc import
# và parse tham số được với diffusers 0.39 / transformers 4.57 / huggingface_hub 0.36.
MAIN_REQUIREMENTS = [
    "diffusers>=0.30,<0.40",
    "transformers>=4.45,<5",
    "huggingface_hub>=0.34,<1.0",
    "accelerate>=0.33",
    "safetensors",
    "datasets",
    "ftfy",
    "tensorboard",
    "lpips",
    "scikit-image",
    "piq",
    "scikit-learn",
    "tabulate",
    "reportlab",
]

# Thư viện cho chế độ LoRA (aspl_lora.py + train_dreambooth_lora.py dùng API cũ của diffusers).
# Cài vào một thư mục riêng và chỉ đưa vào PYTHONPATH của tiến trình con -> không phá môi trường chính.
LEGACY_REQUIREMENTS = [
    "diffusers==0.23.1",
    "huggingface_hub==0.25.2",
    "transformers==4.48.3",
    "tokenizers>=0.21,<0.22",
    "accelerate==0.33.0",
]


def in_colab() -> bool:
    return "google.colab" in sys.modules or os.path.exists("/content")


def check_gpu(min_gb: float = 20.0) -> dict:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Không có GPU. Vào Runtime > Change runtime type > chọn A100 (hoặc L4).")
    props = torch.cuda.get_device_properties(0)
    gb = props.total_memory / 1e9
    bf16 = torch.cuda.is_bf16_supported(including_emulation=False) if _bf16_has_kw() else torch.cuda.is_bf16_supported()
    info = {"name": props.name, "memory_gb": round(gb, 1), "bf16": bf16}
    print(f"GPU: {props.name} | {gb:.1f} GB | bf16 native: {bf16}")
    if not bf16:
        print(
            "!!! GPU này không hỗ trợ bf16 (vd. T4/V100). Code gốc Anti-DreamBooth hard-code bf16 nên sẽ rất chậm "
            "hoặc lỗi. Hãy dùng A100 hoặc L4."
        )
    if gb < min_gb:
        print(f"!!! GPU chỉ có {gb:.1f} GB. ASPL full cần ~35-40 GB (A100 40GB). Với L4 24GB dùng method='aspl_lora'.")
    return info


def _bf16_has_kw() -> bool:
    import inspect

    import torch

    try:
        return "including_emulation" in inspect.signature(torch.cuda.is_bf16_supported).parameters
    except (TypeError, ValueError):
        return False


def install_requirements(cfg: Optional[ArtGuardConfig] = None) -> None:
    print(">>> Cài thư viện chính ...")
    pip_install(MAIN_REQUIREMENTS)
    if cfg is not None and cfg.is_lora:
        install_legacy(cfg)


def install_legacy(cfg: ArtGuardConfig) -> None:
    target = Path(cfg.legacy_pkgs_dir)
    if (target / "diffusers" / "__init__.py").exists():
        print(f">>> Thư viện legacy đã có ở {target}")
        return
    print(f">>> Cài thư viện legacy (diffusers 0.23.1) vào {target} cho chế độ LoRA ...")
    pip_install(["--no-deps", "--target", str(target), *LEGACY_REQUIREMENTS])


def legacy_env(cfg: ArtGuardConfig) -> dict:
    # ẩn peft: xem artguard/launch.py::hide_peft_if_requested
    return {"PYTHONPATH": str(cfg.legacy_pkgs_dir), "ARTGUARD_HIDE_PEFT": "1"}


def clone_upstream(cfg: ArtGuardConfig) -> Path:
    """Clone repo Anti-DreamBooth gốc vào third_party/ (tái sử dụng, không chép code)."""
    dest = cfg.upstream_dir
    if not (dest / "attacks" / "aspl.py").exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            shutil.rmtree(dest)
        run(["git", "clone", cfg.upstream_repo, str(dest)])
    if cfg.upstream_commit:
        subprocess.run(["git", "-C", str(dest), "fetch", "-q", "origin"], check=False)
        run(["git", "-C", str(dest), "checkout", "-q", cfg.upstream_commit])
    head = subprocess.run(["git", "-C", str(dest), "log", "-1", "--oneline"], capture_output=True, text=True)
    print(f">>> Upstream Anti-DreamBooth: {head.stdout.strip()}")
    return dest


def hf_login() -> None:
    """Đăng nhập Hugging Face bằng secret HF_TOKEN của Colab (nếu có)."""
    token = os.environ.get("HF_TOKEN")
    if not token:
        try:
            from google.colab import userdata  # type: ignore

            token = userdata.get("HF_TOKEN")
        except Exception:
            token = None
    if token:
        from huggingface_hub import login

        login(token=token, add_to_git_credential=False)
        print(">>> Đã đăng nhập Hugging Face.")
    else:
        print(">>> Không có HF_TOKEN, tải model công khai không cần đăng nhập.")


def _is_complete_model(path: Path) -> bool:
    need = ["unet", "vae", "text_encoder", "tokenizer", "scheduler", "model_index.json"]
    return all((path / n).exists() for n in need)


def download_model(model_ids, dest: Path) -> str:
    """Tải pipeline SD về ``dest`` (fp32, vì code gốc train ở fp32/bf16). Trả về id đã dùng."""
    dest = Path(dest)
    marker = dest / "SOURCE.txt"
    if _is_complete_model(dest):
        src = marker.read_text().strip() if marker.exists() else "?"
        print(f">>> Model đã có tại {dest} (nguồn: {src})")
        return src
    if isinstance(model_ids, str):
        model_ids = [model_ids]
    from huggingface_hub import snapshot_download

    last_err = None
    for mid in model_ids:
        try:
            print(f">>> Đang tải {mid} ...")
            tmp = Path(str(dest) + ".tmp")
            snapshot_download(
                mid,
                local_dir=tmp,
                allow_patterns=[
                    "model_index.json",
                    "scheduler/*",
                    "tokenizer/*",
                    "text_encoder/config.json",
                    "text_encoder/model.safetensors",
                    "unet/config.json",
                    "unet/diffusion_pytorch_model.safetensors",
                    "vae/config.json",
                    "vae/diffusion_pytorch_model.safetensors",
                    "feature_extractor/*",
                ],
            )
            if not _is_complete_model(tmp):
                raise RuntimeError(f"{mid}: thiếu thành phần sau khi tải")
            if dest.exists():
                shutil.rmtree(dest)
            tmp.rename(dest)
            marker.write_text(mid)
            # bỏ safety checker để code gốc load không cần thành phần này
            _strip_safety_checker(dest / "model_index.json")
            print(f">>> Đã tải {mid} -> {dest}")
            return mid
        except Exception as e:  # thử nguồn tiếp theo
            last_err = e
            print(f"    thất bại: {e.__class__.__name__}: {str(e)[:200]}")
    raise RuntimeError(f"Không tải được model nào trong {model_ids}: {last_err}")


def _strip_safety_checker(model_index: Path) -> None:
    import json

    data = json.loads(model_index.read_text())
    changed = False
    for key in ("safety_checker", "feature_extractor"):
        if key in data and not (model_index.parent / key).exists():
            data[key] = [None, None]
            changed = True
    if "requires_safety_checker" in data:
        data["requires_safety_checker"] = False
        changed = True
    if changed:
        model_index.write_text(json.dumps(data, indent=2))


def setup_all(cfg: ArtGuardConfig, install: bool = True) -> None:
    """Một lệnh làm hết phần chuẩn bị."""
    cfg.validate()
    if install:
        install_requirements(cfg)
    clone_upstream(cfg)
    hf_login()
    download_model(cfg.model_candidates, cfg.base_model_dir)
    if cfg.method == "e_aspl":
        for mid in cfg.ensemble_models:
            download_model(mid, cfg.models_dir / mid.replace("/", "__"))
