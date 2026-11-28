"""Sinh ảnh từ mô hình DreamBooth (full pipeline hoặc base + LoRA).

Script độc lập, chạy trong tiến trình con (tương thích cả diffusers mới lẫn 0.23.1):

    python -m artguard.generate --model <pipeline_dir> [--lora <lora_dir>] \
        --prompts "p1;p2" --out_dir out/ --n 8

Ảnh được lưu theo đúng bố cục của train_dreambooth.py gốc: <out_dir>/<prompt_chuẩn_hoá>/<i>.png
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path


def norm_prompt(prompt: str) -> str:
    # giống hàm infer() trong train_dreambooth.py gốc
    return prompt.lower().replace(",", "").replace(" ", "_")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="thư mục pipeline SD (base hoặc checkpoint DreamBooth)")
    ap.add_argument("--lora", default=None, help="thư mục chứa pytorch_lora_weights.safetensors")
    ap.add_argument("--prompts", required=True, help="các prompt, cách nhau bởi dấu ;")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--steps", type=int, default=100)  # giống infer() của train_dreambooth.py gốc
    ap.add_argument("--guidance", type=float, default=7.5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from artguard.launch import hide_peft_if_requested

    hide_peft_if_requested()  # chế độ LoRA: dùng LoRA nội bộ của diffusers 0.23.1, không dùng peft
    import torch
    from diffusers import StableDiffusionPipeline

    dtype = torch.float16
    pipe = StableDiffusionPipeline.from_pretrained(args.model, torch_dtype=dtype, safety_checker=None)
    if args.lora:
        pipe.load_lora_weights(args.lora)
    pipe = pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)

    gen = torch.Generator("cuda").manual_seed(args.seed)
    for prompt in [p.strip() for p in args.prompts.split(";") if p.strip()]:
        out = Path(args.out_dir) / norm_prompt(prompt)
        out.mkdir(parents=True, exist_ok=True)
        print(f">>> {prompt}", flush=True)
        done = 0
        while done < args.n:
            bs = min(args.batch, args.n - done)
            images = pipe([prompt] * bs, num_inference_steps=args.steps, guidance_scale=args.guidance, generator=gen).images
            for img in images:
                img.save(out / f"{done}.png")
                done += 1
    del pipe
    torch.cuda.empty_cache()


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
