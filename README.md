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
| Tải tranh chân dung từ WikiArt theo hoạ sĩ | `artguard/wikiart.py` |
| Độ đo: PSNR/SSIM/LPIPS, CLIP, BRISQUE | `artguard/metrics.py` |
| Benchmark: giám khảo nhận diện phong cách, điểm bảo vệ | `artguard/benchmark.py` |
| Các bước cấp cao, mỗi cell notebook gọi một hàm | `artguard/workflow.py` |
| Kiểm tra độ bền trước JPEG, blur, resize, noise | `artguard/robustness.py` |
| Trực quan hoá | `artguard/viz.py` |
| **Notebook Colab điều khiển toàn bộ** | `notebooks/ArtGuard_Colab.ipynb` |

Repo gốc được clone vào `third_party/Anti-DreamBooth` lúc chạy. Code của nó không được chép vào project này.

## Cách chạy trên Google Colab

1. Mở `notebooks/ArtGuard_Colab.ipynb` trên Colab (File → Open notebook → GitHub).
2. Runtime → Change runtime type → **A100** (hoặc **L4** nếu dùng `aspl_lora`).
3. Chạy lần lượt các cell. Mỗi cell gọi đúng một hàm trong `artguard/workflow.py`. Chỉ cell số 2 (cấu hình) là cần sửa.

Mặc định hệ thống **tự tải tranh chân dung từ WikiArt** (dataset `huggan/wikiart` trên Hugging Face). Nó chỉ đọc
những file chứa tranh cần dùng, mất khoảng 2 phút. Muốn dùng tranh của mình thì đặt `DATA_SOURCE="folder"` và để
12–30 bức vào `My Drive/artguard/input/`.

## Thiết kế thí nghiệm

Tranh của một hoạ sĩ được chia làm 3 tập, giống giao thức của bài báo gốc:

| Tập | Số tranh | Vai trò |
|---|---|---|
| **A** | 5 | tranh sạch, dùng để train mô hình surrogate của ASPL |
| **B** | 5 | được thêm nhiễu. Kẻ sao chép lấy tập này để fine-tune DreamBooth |
| **C** | 8 | **test giữ riêng**, không bao giờ đưa vào train, chỉ dùng để chấm phong cách |

Kẻ sao chép được giả lập bằng 3 kịch bản, dùng cùng prompt và cùng số ảnh sinh:

1. **SD gốc:** chưa train gì. Đây là mức "không học được gì".
2. **Sao chép tranh sạch:** DreamBooth train trên tập B gốc.
3. **Sao chép tranh đã bảo vệ:** DreamBooth train trên tập B đã có nhiễu.

## Benchmark

**(1) Nhiễu có khó thấy không?** So sánh tập B sạch với tập B đã bảo vệ bằng PSNR (≥ 30dB), SSIM (≥ 0.90), LPIPS (≤ 0.10) và L∞.

**(2) Máy có sao chép được phong cách không?** Chỉ số chính là **tỉ lệ nhận diện phong cách**. Một giám khảo
(embedding CLIP + logistic regression) được train để phân biệt tranh *khác* của hoạ sĩ với tranh của 10 hoạ sĩ khác.
Giám khảo không dùng tranh nào của tập A, B hay C. Độ tin cậy của giám khảo được báo cáo qua cross-validation và
tỉ lệ nhận đúng tranh thật ở tập C. Sau đó giám khảo chấm các ảnh mà 3 kịch bản sinh ra.

```
Điểm bảo vệ = (tỉ lệ_sạch − tỉ lệ_bảo vệ) / (tỉ lệ_sạch − tỉ lệ_SD gốc)
   ≥ 70%: bảo vệ thành công | 30–70%: một phần | < 30%: yếu
```

Các cột phụ:
- độ giống tranh thật ở tập C (cosine CLIP);
- độ khớp prompt;
- BRISQUE (chất lượng ảnh sinh, càng cao càng kém).

Phần tuỳ chọn:
- **độ bền:** kẻ sao chép nén JPEG, làm mờ hoặc resize tranh trước khi train;
- **quét `pgd_eps`:** vẽ đường đánh đổi giữa độ khó thấy và độ bảo vệ.

Kết quả được lưu vào `My Drive/artguard/results/<thí nghiệm>/`, gồm:
- `benchmark.md`, `.csv`, `.json`;
- `protected_<method>/full_res/`: tranh đã bảo vệ để đăng;
- `data/`, `logs/`.

## Lưu ý quan trọng

- Code gốc **hard-code bf16** nên cần GPU Ampere trở lên (A100, L4). T4 không chạy được.
- ASPL full fine-tune cần khoảng 35 đến 40 GB VRAM. Trên GPU 24 GB hãy dùng `method="aspl_lora"`. Chế độ LoRA cần
  diffusers 0.23.1, bản này được cài riêng vào `/content/legacy_pkgs` và chỉ dùng cho tiến trình con, nên môi trường chính không bị ảnh hưởng.
- **Đăng tranh dưới dạng PNG.** Nén JPEG làm nhiễu yếu đi. Phần tuỳ chọn A trong notebook đo xem nhiễu yếu đi bao nhiêu.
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
