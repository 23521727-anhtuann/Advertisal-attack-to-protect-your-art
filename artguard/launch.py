"""Chạy một script của repo Anti-DreamBooth gốc mà KHÔNG sửa file gốc.

    python -m artguard.launch <đường_dẫn_script.py> [tham số của script...]

Trước khi chạy, module này vá vài điểm không tương thích giữa code gốc (viết cho
diffusers 0.13 / huggingface_hub cũ) và môi trường Colab hiện tại, rồi thực thi
script bằng ``runpy`` như thể gọi ``python script.py``.
"""

from __future__ import annotations

import os
import runpy
import sys


def _patch_huggingface_hub() -> None:
    """train_dreambooth.py import ``HfFolder`` (đã bị xoá ở huggingface_hub>=1.0)."""
    try:
        import huggingface_hub as hub
    except ImportError:
        return
    if not hasattr(hub, "HfFolder"):

        class HfFolder:  # shim tối thiểu, code gốc chỉ dùng get_token()
            @staticmethod
            def get_token():
                return hub.get_token()

            @staticmethod
            def save_token(token):
                hub.login(token=token, add_to_git_credential=False)

        hub.HfFolder = HfFolder


def hide_peft_if_requested() -> None:
    """Chế độ LoRA (diffusers 0.23.1): nếu thấy thư viện `peft`, diffusers bật "PEFT backend" và
    thay LoRACompatibleLinear bằng nn.Linear -> aspl_lora.py gốc lỗi `no attribute 'set_lora_layer'`.
    Đặt sys.modules['peft'] = None để diffusers coi như không có peft (giống môi trường repo gốc test)."""
    if os.environ.get("ARTGUARD_HIDE_PEFT") == "1":
        sys.modules["peft"] = None


def _patch_tf32() -> None:
    # Tăng tốc trên GPU Ampere (A100/L4) - không ảnh hưởng kết quả đáng kể.
    try:
        import torch

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    except Exception:
        pass


def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    script = os.path.abspath(sys.argv[1])
    hide_peft_if_requested()
    _patch_huggingface_hub()
    _patch_tf32()
    # để script tìm thấy module cùng thư mục (giống `python script.py`)
    sys.path.insert(0, os.path.dirname(script))
    sys.argv = [script] + sys.argv[2:]
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
