"""ArtGuard: bảo vệ tranh khỏi bắt chước phong cách bằng DreamBooth.

Xây dựng trên repo Anti-DreamBooth (VinAI Research, ICCV'23) - các thuật toán
ASPL / FSMG / E-ASPL / ASPL-LoRA và script train DreamBooth được TÁI SỬ DỤNG nguyên
trạng (clone vào third_party/), package này chỉ thêm phần điều phối, dữ liệu tranh,
đánh giá và trực quan hoá.
"""

from .config import ArtGuardConfig, quick_test_preset  # noqa: F401

__version__ = "0.1.0"
