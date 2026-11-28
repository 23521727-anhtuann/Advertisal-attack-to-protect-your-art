"""Cấu hình cho toàn bộ hệ thống ArtGuard.

Mọi tham số của một lần chạy (đường dẫn, mô hình, thuật toán tấn công, siêu tham số
PGD, DreamBooth, đánh giá) nằm trong một ``ArtGuardConfig`` duy nhất, để notebook
Colab chỉ cần sửa một chỗ.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import List, Optional

# Repo tham khảo được tái sử dụng (không copy code, chỉ clone về và gọi script).
UPSTREAM_REPO = "https://github.com/VinAIResearch/Anti-DreamBooth.git"
# Commit đã kiểm tra tương thích. Đổi thành None để luôn lấy bản mới nhất.
UPSTREAM_COMMIT = "c97e891b8844952a2150160eeb6d73d23f625041"

# Các mô hình thử lần lượt khi tải (SD 2.1 base là mặc định của bài báo).
DEFAULT_MODEL_CANDIDATES = [
    "stabilityai/stable-diffusion-2-1-base",
    "Manojb/stable-diffusion-2-1-base",
    "stable-diffusion-v1-5/stable-diffusion-v1-5",
]

# Thuật toán hỗ trợ -> script trong repo gốc
#   aspl   : Alternating Surrogate and Perturbation Learning (khuyến nghị)
#   fsmg   : Fully-trained Surrogate Model Guidance (cần train DreamBooth tham chiếu trước)
#   e_aspl : ASPL ensemble nhiều phiên bản SD (rất nặng)
#   aspl_lora : ASPL với surrogate LoRA (nhẹ hơn, dùng diffusers 0.23.1 riêng)
ATTACK_SCRIPTS = {
    "aspl": "attacks/aspl.py",
    "fsmg": "attacks/fsmg.py",
    "e_aspl": "attacks/ensemble_aspl.py",
    "aspl_lora": "attacks/aspl_lora.py",
}


@dataclass
class ArtGuardConfig:
    # ----------------------------- đường dẫn -----------------------------
    project_dir: str = "/content/Advertisal-attack-to-protect-your-art"
    work_dir: str = "/content/artguard_work"  # ổ local của Colab (nhanh)
    input_dir: str = "/content/drive/MyDrive/artguard/input"  # tranh gốc của bạn
    results_dir: str = "/content/drive/MyDrive/artguard/results"  # kết quả lưu lại Drive
    experiment_name: str = "my_artist"

    # ----------------------------- mô hình -----------------------------
    model_candidates: List[str] = field(default_factory=lambda: list(DEFAULT_MODEL_CANDIDATES))
    # dùng cho e_aspl: danh sách model id (sẽ được tải về local)
    ensemble_models: List[str] = field(
        default_factory=lambda: [
            "CompVis/stable-diffusion-v1-4",
            "stable-diffusion-v1-5/stable-diffusion-v1-5",
            "stabilityai/stable-diffusion-2-1-base",
        ]
    )

    # ----------------------------- dữ liệu -----------------------------
    # "wikiart": tự tải tranh của `wikiart_artist` | "folder": dùng tranh của bạn trong input_dir
    data_source: str = "wikiart"
    wikiart_artist: str = "amedeo-modigliani"
    wikiart_genre: str = "portrait"
    resolution: int = 512
    # "abc": giao thức thí nghiệm  A = sạch (train surrogate), B = được bảo vệ (kẻ sao chép lấy để train),
    #        C = tập TEST giữ riêng, không bao giờ train -> dùng để chấm phong cách
    # "all": bảo vệ toàn bộ tranh (A = B = tất cả) - dùng khi muốn đăng tranh thật, không có tập test
    split_mode: str = "abc"
    n_a: int = 5
    n_b: int = 5
    n_c: int = 8
    # "crop"  : cắt ô vuông (lệch lên trên với tranh dọc để giữ khuôn mặt) - tốt cho thí nghiệm
    # "resize": kéo méo về 512x512 - bảo vệ được TOÀN BỘ khung hình khi xuất full-res để đăng
    resize_mode: str = "crop"
    max_images: int = 30

    # ----------------------------- prompt (chân dung) -----------------------------
    instance_prompt: str = "a portrait painting in the style of sks artist"
    class_prompt: str = "a portrait painting"
    inference_prompts: List[str] = field(
        default_factory=lambda: [
            "a portrait painting in the style of sks artist",
            "a portrait of a young woman in the style of sks artist",
            "a portrait of an old man with a beard in the style of sks artist",
            "a portrait of a child in the style of sks artist",
        ]
    )
    num_class_images: int = 200

    # ----------------------------- tấn công (PGD) -----------------------------
    method: str = "aspl"  # aspl | fsmg | e_aspl | aspl_lora
    targeted: bool = False  # T-ASPL / T-FSMG: đẩy ảnh về phía target_image
    target_image: Optional[str] = None  # None -> dùng data/target.jpg của repo gốc
    pgd_eps: float = 0.05  # ngân sách nhiễu L_inf trên thang [-1, 1] (0.05 ~ 6.4/255)
    pgd_alpha: float = 0.005  # bước PGD
    attack_steps: int = 50  # ASPL: số vòng lặp ngoài; FSMG: số bước
    attack_f_steps: int = 3  # ASPL: số bước train surrogate mỗi vòng
    attack_adv_steps: int = 6  # ASPL: số bước PGD mỗi vòng
    attack_ckpt_every: int = 10
    attack_lr: float = 5e-7
    lora_rank: int = 4
    tag: str = ""  # hậu tố thêm vào tên thí nghiệm tấn công (vd. khi quét pgd_eps)

    # ----------------------------- DreamBooth (kẻ tấn công giả lập) -----------------------------
    db_steps: int = 1000
    db_ckpt_every: int = 500
    db_lr: float = 5e-7
    db_batch_size: int = 2
    db_lora_lr: float = 1e-4
    seed: int = 0

    # ----------------------------- sinh ảnh & đánh giá -----------------------------
    gen_images_per_prompt: int = 16  # = số ảnh train_dreambooth.py gốc sinh cho mỗi prompt
    gen_steps: int = 100  # giống code gốc, để ảnh của SD gốc / LoRA so sánh công bằng
    guidance_scale: float = 7.5
    clip_model: str = "openai/clip-vit-large-patch14"

    # ----------------------------- môi trường -----------------------------
    upstream_repo: str = UPSTREAM_REPO
    upstream_commit: Optional[str] = UPSTREAM_COMMIT
    legacy_pkgs_dir: str = "/content/legacy_pkgs"  # diffusers 0.23.1 cho chế độ LoRA

    # ===================================================================
    # Đường dẫn suy ra
    # ===================================================================
    @property
    def upstream_dir(self) -> Path:
        return Path(self.project_dir) / "third_party" / "Anti-DreamBooth"

    @property
    def exp_dir(self) -> Path:
        return Path(self.work_dir) / self.experiment_name

    @property
    def models_dir(self) -> Path:
        return Path(self.work_dir) / "models"

    @property
    def base_model_dir(self) -> Path:
        return self.models_dir / "sd-base"

    @property
    def data_dir(self) -> Path:
        return self.exp_dir / "data"

    @property
    def set_a(self) -> Path:
        return self.data_dir / "set_A"

    @property
    def set_b(self) -> Path:
        return self.data_dir / "set_B"

    @property
    def set_c(self) -> Path:
        return self.data_dir / "set_C"

    @property
    def wikiart_dir(self) -> Path:
        return Path(self.work_dir) / "wikiart" / f"{self.wikiart_artist}_{self.wikiart_genre}"

    @property
    def judge_neg_dir(self) -> Path:
        """Tranh của các hoạ sĩ khác (mẫu âm cho giám khảo nhận diện phong cách)."""
        if self.data_source == "wikiart":
            return self.wikiart_dir / "judge_neg"
        return Path(self.work_dir) / "wikiart" / f"_others_{self.wikiart_genre}" / "judge_neg"

    @property
    def source_dir(self) -> Path:
        return self.wikiart_dir / "main" if self.data_source == "wikiart" else Path(self.input_dir)

    @property
    def class_dir(self) -> Path:
        # ảnh class dùng chung giữa các thí nghiệm (tốn thời gian sinh)
        slug = self.class_prompt.lower().replace(" ", "_")
        return Path(self.work_dir) / "class_images" / slug

    @property
    def attack_name(self) -> str:
        return ("t_" if self.targeted else "") + self.method + self.tag

    @property
    def attack_dir(self) -> Path:
        return self.exp_dir / f"attack_{self.attack_name}"

    @property
    def is_lora(self) -> bool:
        return self.method.endswith("_lora")

    # ===================================================================
    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False))

    @classmethod
    def load(cls, path) -> "ArtGuardConfig":
        data = json.loads(Path(path).read_text())
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in names})

    def validate(self) -> None:
        if self.method not in ATTACK_SCRIPTS:
            raise ValueError(f"method phải là một trong {list(ATTACK_SCRIPTS)}, nhận '{self.method}'")
        if self.split_mode not in ("abc", "all"):
            raise ValueError("split_mode phải là 'abc' hoặc 'all'")
        if self.data_source not in ("wikiart", "folder"):
            raise ValueError("data_source phải là 'wikiart' hoặc 'folder'")
        if self.resize_mode not in ("crop", "resize"):
            raise ValueError("resize_mode phải là 'crop' hoặc 'resize'")
        if self.targeted and self.method not in ("aspl", "fsmg", "aspl_lora"):
            raise ValueError("targeted chỉ hỗ trợ aspl, fsmg, aspl_lora")
        if not 0 < self.pgd_eps <= 0.5:
            raise ValueError("pgd_eps nên nằm trong (0, 0.5]")
        if "sks" not in self.instance_prompt:
            raise ValueError("instance_prompt phải chứa từ định danh 'sks'")


def quick_test_preset(**overrides) -> ArtGuardConfig:
    """Cấu hình chạy nhanh (~30-40 phút trên A100) để kiểm tra pipeline trước khi chạy thật."""
    cfg = ArtGuardConfig(
        num_class_images=50,
        attack_steps=10,
        attack_ckpt_every=5,
        db_steps=400,
        db_ckpt_every=400,
        inference_prompts=[
            "a portrait painting in the style of sks artist",
            "a portrait of an old man with a beard in the style of sks artist",
        ],
    )
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg
