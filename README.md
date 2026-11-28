# ArtGuard: dùng tấn công đối kháng để bảo vệ tranh khỏi bị AI bắt chước phong cách

Đồ án này xây dựng trên **Anti-DreamBooth** ([VinAI Research, ICCV'23](https://github.com/VinAIResearch/Anti-DreamBooth)).
Hệ thống thêm một lớp nhiễu rất nhỏ (gần như không nhìn thấy) vào tranh trước khi đăng lên mạng. Nếu ai đó lấy
những bức tranh này để fine-tune Stable Diffusion bằng DreamBooth nhằm bắt chước phong cách của hoạ sĩ, mô hình
thu được sẽ sinh ra ảnh lỗi và kém chất lượng.

## Tái sử dụng repo gốc, không viết lại

| Thành phần | Nguồn |
|---|---|
| Thuật toán ASPL, T-ASPL, FSMG, T-FSMG, E-ASPL, ASPL-LoRA | **repo gốc**, `attacks/*.py` |
| Huấn luyện DreamBooth (full và LoRA), sinh ảnh khi checkpoint | **repo gốc**, `train_dreambooth*.py` |
| Clone repo gốc theo commit cố định, cài thư viện, tải model | `artguard/env.py` |
| Lớp vá tương thích với thư viện mới, chạy script gốc không cần sửa | `artguard/launch.py` |
| Xử lý tranh (nhiều kích thước, định dạng), chia set, xuất bản full-res | `artguard/data.py` |
| Điều phối pipeline, dựng lệnh gọi script gốc | `artguard/pipeline.py` |
| Đánh giá dành cho tranh: PSNR/SSIM/LPIPS, CLIP style similarity, BRISQUE | `artguard/metrics.py` |
| Kiểm tra độ bền trước JPEG, blur, resize, noise | `artguard/robustness.py` |
| Trực quan hoá | `artguard/viz.py` |
| **Notebook Colab điều khiển toàn bộ** | `notebooks/ArtGuard_Colab.ipynb` |

Repo gốc được clone vào `third_party/Anti-DreamBooth` lúc chạy. Code của nó không được chép vào project này.

## Cách chạy trên Google Colab

1. Upload 4 đến 20 bức tranh của **cùng một hoạ sĩ / phong cách** vào `My Drive/artguard/input/`.
2. Mở `notebooks/ArtGuard_Colab.ipynb` trên Colab (File → Open notebook → GitHub, hoặc upload file).
3. Runtime → Change runtime type → **A100**. Với `aspl_lora` có thể dùng **L4**.
4. (Tuỳ chọn) Thêm secret `HF_TOKEN`. Nếu repo này để private thì thêm cả `GITHUB_TOKEN`.
5. Chạy lần lượt các cell. Nên bật `QUICK_TEST` cho lần chạy đầu tiên.

Kết quả được lưu ở `My Drive/artguard/results/<experiment>/`:

```
data/                     tranh 512px (set_A, set_B), bản gốc, manifest.json
protected_<method>/512/   tranh đã bảo vệ 512px
protected_<method>/full_res/  tranh đã bảo vệ ở độ phân giải gốc  ← file để đăng
dreambooth_clean/...      ảnh do DreamBooth sinh ra khi train trên tranh sạch (baseline)
dreambooth_<method>/...   ảnh do DreamBooth sinh ra khi train trên tranh đã bảo vệ
metrics_<method>.json     các độ đo
logs/                     log đầy đủ của từng bước
```

## Thiết kế thí nghiệm

- **split_mode="split"** (giao thức của bài báo): một nửa số tranh (set_A, sạch) dùng để train surrogate, nửa còn
  lại (set_B) được thêm nhiễu. Baseline và defended đều train DreamBooth trên set_B, chỉ khác ở chỗ sạch hay đã có
  nhiễu, nên số lượng tranh bằng nhau và so sánh công bằng.
- **split_mode="all"**: bảo vệ toàn bộ tranh. Dùng chế độ này khi muốn đăng tranh thật.
- Prompt mặc định: `"a painting in the style of sks artist"` và class `"a painting"`. Repo gốc dùng `"a photo of sks person"` vì làm trên khuôn mặt.

### Độ đo

Repo gốc dùng các độ đo khuôn mặt (FDFR, ISM, SER-FIQ), không áp dụng được cho tranh. Đồ án dùng:

| Độ đo | So sánh giữa | Mong muốn |
|---|---|---|
| PSNR, SSIM, LPIPS, L∞ | tranh sạch và tranh đã bảo vệ | PSNR cao, SSIM gần 1, LPIPS thấp (nhiễu khó thấy) |
| CLIP style similarity | ảnh sinh ra và tranh gốc của hoạ sĩ | **giảm** so với baseline |
| CLIP prompt score | ảnh sinh ra và nội dung prompt | giảm, vì ảnh sinh bị hỏng |
| BRISQUE | chất lượng ảnh sinh ra (không cần ảnh tham chiếu) | **tăng**, tức chất lượng kém đi |

## Lưu ý quan trọng

- Code gốc **hard-code bf16** nên cần GPU Ampere trở lên (A100, L4). T4 không chạy được.
- ASPL full fine-tune cần khoảng 35 đến 40 GB VRAM. Trên GPU 24 GB hãy dùng `method="aspl_lora"`. Chế độ LoRA cần
  diffusers 0.23.1, bản này được cài riêng vào `/content/legacy_pkgs` và chỉ dùng cho tiến trình con, nên môi trường chính không bị ảnh hưởng.
- **Đăng tranh dưới dạng PNG.** Nén JPEG làm nhiễu yếu đi. Mục 8 trong notebook đo xem nhiễu yếu đi bao nhiêu.
- Bản full-res có được bằng cách phóng to nhiễu 512px rồi cộng vào ảnh gốc. Cách này chỉ là xấp xỉ, hiệu quả có thể
  thấp hơn bản 512px.

## Kiểm thử (CPU, không cần GPU)

```bash
pip install -r requirements.txt pytest
pytest -q tests/
```

## Trích dẫn

```bibtex
@InProceedings{le_etal2023antidreambooth,
  title={Anti-DreamBooth: Protecting users from personalized text-to-image synthesis},
  author={Thanh Van Le, Hao Phung, Thuan Hoang Nguyen, Quan Dao, Ngoc Tran and Anh Tran},
  booktitle={Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  year={2023}
}
```
