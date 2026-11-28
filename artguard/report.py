"""Xuất báo cáo PDF từ kết quả thí nghiệm (số liệu + hình trong thư mục thí nghiệm).

    from artguard.report import build_report
    build_report(cfg)          # -> <exp_dir>/report.pdf

Mọi con số và hình trong báo cáo đều đọc từ file kết quả thật (benchmark.json, config.json,
figures/), không có số liệu viết tay. Font DejaVu Sans (đi kèm matplotlib) hiển thị được tiếng Việt.
"""

from __future__ import annotations

import datetime as _dt
import json
from pathlib import Path
from typing import Dict, List, Optional
from xml.sax.saxutils import escape

from .config import ArtGuardConfig

# ---------------------------------------------------------------------------
# Font & style
# ---------------------------------------------------------------------------
_FONTS_READY = False


def _register_fonts() -> None:
    global _FONTS_READY
    if _FONTS_READY:
        return
    import matplotlib
    from reportlab.lib.fonts import addMapping
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    ttf = Path(matplotlib.__file__).parent / "mpl-data" / "fonts" / "ttf"
    pdfmetrics.registerFont(TTFont("DejaVu", str(ttf / "DejaVuSans.ttf")))
    pdfmetrics.registerFont(TTFont("DejaVu-Bold", str(ttf / "DejaVuSans-Bold.ttf")))
    pdfmetrics.registerFont(TTFont("DejaVu-Italic", str(ttf / "DejaVuSans-Oblique.ttf")))
    pdfmetrics.registerFont(TTFont("DejaVu-BoldItalic", str(ttf / "DejaVuSans-BoldOblique.ttf")))
    addMapping("DejaVu", 0, 0, "DejaVu")
    addMapping("DejaVu", 1, 0, "DejaVu-Bold")
    addMapping("DejaVu", 0, 1, "DejaVu-Italic")
    addMapping("DejaVu", 1, 1, "DejaVu-BoldItalic")
    _FONTS_READY = True


def _styles():
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
    from reportlab.lib.styles import ParagraphStyle

    ink, muted, accent = colors.HexColor("#1f2328"), colors.HexColor("#57606a"), colors.HexColor("#1a5fb4")
    base = dict(fontName="DejaVu", textColor=ink)
    return {
        "title": ParagraphStyle("title", fontSize=16.5, leading=23, alignment=TA_CENTER, spaceAfter=6,
                                **{**base, "fontName": "DejaVu-Bold"}),
        "subtitle": ParagraphStyle("subtitle", fontSize=10.5, leading=15, alignment=TA_CENTER,
                                   **{**base, "textColor": muted}),
        "h1": ParagraphStyle("h1", fontSize=14, leading=19, spaceBefore=14, spaceAfter=6, keepWithNext=1,
                             **{**base, "fontName": "DejaVu-Bold", "textColor": accent}),
        "h2": ParagraphStyle("h2", fontSize=11.5, leading=16, spaceBefore=9, spaceAfter=4, keepWithNext=1,
                             **{**base, "fontName": "DejaVu-Bold"}),
        "body": ParagraphStyle("body", fontSize=9.8, leading=14.5, alignment=TA_JUSTIFY, spaceAfter=5, **base),
        "bullet": ParagraphStyle("bullet", fontSize=9.8, leading=14.5, leftIndent=14, bulletIndent=4,
                                 spaceAfter=2, **base),
        "caption": ParagraphStyle("caption", fontSize=8.6, leading=12, alignment=TA_CENTER, spaceBefore=3,
                                  spaceAfter=10, **{**base, "textColor": muted, "fontName": "DejaVu-Italic"}),
        "cell": ParagraphStyle("cell", fontSize=8.6, leading=11.5, **base),
        "cellb": ParagraphStyle("cellb", fontSize=8.6, leading=11.5, **{**base, "fontName": "DejaVu-Bold"}),
        "box": ParagraphStyle("box", fontSize=10, leading=15, **base),
        "mono": ParagraphStyle("mono", fontSize=8, leading=11, **{**base, "textColor": muted}),
    }


# ---------------------------------------------------------------------------
# Khối dựng sẵn
# ---------------------------------------------------------------------------
def _p(text: str, style) -> "Paragraph":
    from reportlab.platypus import Paragraph

    return Paragraph(text, style)


def _bullets(items: List[str], st, symbol: str = "•") -> list:
    from reportlab.platypus import Paragraph

    return [Paragraph(t, st["bullet"], bulletText=symbol) for t in items]


def _table(rows: List[List[str]], st, col_widths=None, header=True, highlight_row: Optional[int] = None):
    from reportlab.lib import colors
    from reportlab.platypus import Table, TableStyle

    data = [[_p(str(c), st["cellb"] if (header and i == 0) else st["cell"]) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=col_widths, repeatRows=1 if header else 0, hAlign="CENTER")
    style = [
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#d0d7de")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]
    if header:
        style.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef2f6")))
    if highlight_row is not None:
        style.append(("BACKGROUND", (0, highlight_row), (-1, highlight_row), colors.HexColor("#e6f4ea")))
    t.setStyle(TableStyle(style))
    return t


def _box(html: str, st, color="#f3f8ff", border="#1a5fb4"):
    from reportlab.lib import colors
    from reportlab.platypus import Table, TableStyle

    t = Table([[_p(html, st["box"])]], colWidths=["100%"])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(color)),
        ("LINEBEFORE", (0, 0), (0, -1), 3, colors.HexColor(border)),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
    ]))
    return t


def _image(path: Path, max_w: float, max_h: float):
    from reportlab.platypus import Image
    from PIL import Image as PILImage

    w, h = PILImage.open(path).size
    scale = min(max_w / w, max_h / h)
    return Image(str(path), width=w * scale, height=h * scale)


def _figure(path: Path, caption: str, st, frame_w: float, max_h: float, story: list, num: List[int]) -> None:
    from reportlab.platypus import KeepTogether

    if not path.exists():
        return
    num[0] += 1
    story.append(KeepTogether([_image(path, frame_w, max_h), _p(f"Hình {num[0]}. {caption}", st["caption"])]))


def _pct(x) -> str:
    return "-" if x is None else f"{100 * x:.0f}%"


def _f(x, nd=3) -> str:
    return "-" if x is None else f"{x:.{nd}f}"


# ---------------------------------------------------------------------------
# Báo cáo
# ---------------------------------------------------------------------------
LABELS = {"sd_base": "SD gốc (chưa học gì)", "clean": "Học từ tranh SẠCH"}


def _label(k: str) -> str:
    return LABELS.get(k, f"Học từ tranh ĐÃ BẢO VỆ ({k})")


def _verdict(ps: Optional[float]) -> str:
    if ps is None:
        return "KHÔNG KẾT LUẬN ĐƯỢC (mô hình học từ tranh sạch cũng chưa bắt chước được phong cách)"
    if ps >= 0.7:
        return f"BẢO VỆ THÀNH CÔNG (điểm bảo vệ {ps:.0%})"
    if ps >= 0.3:
        return f"BẢO VỆ MỘT PHẦN (điểm bảo vệ {ps:.0%})"
    return f"BẢO VỆ YẾU (điểm bảo vệ {ps:.0%})"


def build_report(cfg: ArtGuardConfig, out_path=None, author: str = "", title: Optional[str] = None) -> Path:
    try:
        import reportlab  # noqa: F401
    except ImportError:
        from .runner import pip_install

        pip_install(["reportlab"])
    _register_fonts()
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import cm
    from reportlab.platypus import PageBreak, SimpleDocTemplate, Spacer

    from .benchmark import visibility_verdict

    exp = cfg.exp_dir
    bench_file = exp / "benchmark.json"
    if not bench_file.exists():
        raise FileNotFoundError(f"Chưa có {bench_file}. Hãy chạy bước benchmark (cell 7) trước.")
    bench = json.loads(bench_file.read_text())
    conf = json.loads((exp / "config.json").read_text()) if (exp / "config.json").exists() else cfg.to_dict()
    manifest = json.loads((cfg.data_dir / "manifest.json").read_text()) if (cfg.data_dir / "manifest.json").exists() else {}
    fig_dir = exp / "figures"
    st = _styles()
    out_path = Path(out_path or exp / "report.pdf")

    margin = 1.8 * cm
    frame_w = A4[0] - 2 * margin
    attack = bench.get("attack", cfg.attack_name)
    models: Dict = bench["models"]
    defended_key = next((k for k in models if k not in ("sd_base", "clean")), None)
    d = models.get(defended_key, {}) if defended_key else {}
    clean, base = models.get("clean", {}), models.get("sd_base", {})
    pert = bench.get("perturbation", {})
    judge = bench.get("judge", {})
    is_quick = conf.get("attack_steps", 50) < 50 or conf.get("db_steps", 1000) < 1000
    artist = bench.get("artist", conf.get("wikiart_artist", ""))
    n_a, n_b, n_c = (len(manifest.get(k, [])) for k in ("set_A", "set_B", "set_C"))
    eps = conf.get("pgd_eps", cfg.pgd_eps)
    num = [0]
    story: list = []

    # ------------------------------------------------------------- trang bìa
    story += [Spacer(1, 3.2 * cm),
              _p(escape(title) if title else
                 "Bảo vệ tranh nghệ thuật khỏi bị AI bắt chước phong cách<br/>bằng tấn công đối kháng", st["title"]),
              Spacer(1, 6),
              _p("Báo cáo thực nghiệm dựa trên Anti-DreamBooth (Le và cộng sự, ICCV 2023)", st["subtitle"]),
              Spacer(1, 1.2 * cm)]
    cover_rows = [
        ["Hoạ sĩ / dữ liệu", escape(str(artist))],
        ["Phương pháp bảo vệ", escape(attack.upper())],
        ["Độ mạnh nhiễu (pgd_eps)", f"{eps} (≈ ±{eps * 127.5:.0f}/255 mỗi điểm ảnh)"],
        ["Loại lần chạy", "Chạy thử nhanh (quick test)" if is_quick else "Chạy đầy đủ"],
        ["Ngày tạo báo cáo", _dt.date.today().strftime("%d/%m/%Y")],
    ]
    if author:
        cover_rows.insert(0, ["Người thực hiện", escape(author)])
    story.append(_table(cover_rows, st, col_widths=[5.2 * cm, frame_w - 5.2 * cm], header=False))
    story.append(Spacer(1, 1 * cm))
    ps = d.get("protection_score")
    summary = (
        f"<b>Kết quả chính.</b> Khi kẻ sao chép học từ tranh <b>sạch</b>, giám khảo nhận "
        f"<b>{_pct(clean.get('style_rate'))}</b> ảnh sinh ra là phong cách của hoạ sĩ. Khi học từ tranh "
        f"<b>đã bảo vệ</b>, tỉ lệ này chỉ còn <b>{_pct(d.get('style_rate'))}</b> (Stable Diffusion gốc chưa học: "
        f"{_pct(base.get('style_rate'))}). Kết luận: <b>{_verdict(ps)}</b>."
    )
    if pert:
        summary += (f" Nhiễu bảo vệ: PSNR {pert['psnr']:.1f} dB, SSIM {pert['ssim']:.3f}, "
                    f"LPIPS {_f(pert.get('lpips'))}.")
    story.append(_box(summary, st))
    if is_quick:
        story.append(Spacer(1, 8))
        story.append(_box("<b>Lưu ý:</b> đây là lần chạy thử nhanh (ít vòng tối ưu nhiễu và ít bước huấn luyện "
                          "hơn cấu hình của bài báo). Các con số chỉ mang tính tham khảo; kết quả chính thức cần "
                          "lấy từ lần chạy đầy đủ.", st, color="#fff8e6", border="#bf8700"))
    story.append(PageBreak())

    # ------------------------------------------------------------- 1. bài toán & kỹ thuật
    story.append(_p("1. Bài toán", st["h1"]))
    story.append(_p(
        "Các mô hình sinh ảnh như <b>Stable Diffusion (SD)</b> có thể được tinh chỉnh bằng <b>DreamBooth</b>: chỉ "
        "cần khoảng 5 bức tranh của một hoạ sĩ và vài chục phút GPU, mô hình học được phong cách đó và gắn nó với "
        "một từ khoá hiếm (\"sks\"). Từ đó bất kỳ ai cũng có thể sinh vô số tranh mới mang phong cách của hoạ sĩ "
        "mà không cần sự đồng ý. Đồ án xây dựng hệ thống thêm một lớp <b>nhiễu rất nhỏ</b> vào tranh trước khi "
        "đăng, sao cho mắt người khó nhận ra nhưng mô hình học từ những bức tranh này sẽ học sai.", st["body"]))

    story.append(_p("2. Kỹ thuật (tóm tắt)", st["h1"]))
    story.append(_p("2.1. DreamBooth học như thế nào", st["h2"]))
    story.append(_p(
        "SD được huấn luyện bằng bài toán <i>đoán nhiễu</i>: tranh x được nén thành latent z, trộn với nhiễu ngẫu "
        "nhiên ε ở mức t, rồi mạng UNet ε<sub>θ</sub> phải đoán lại ε dựa trên câu mô tả c. Hàm mất mát là sai số "
        "bình phương L(θ, x) = E<sub>ε,t</sub> ‖ε − ε<sub>θ</sub>(z<sub>t</sub>, t, c)‖². DreamBooth tối thiểu hoá "
        "L trên vài tranh của hoạ sĩ với câu \"... in the style of sks artist\", cộng thêm một số hạng "
        "<i>prior preservation</i> trên ảnh cùng loại để mô hình không quên kiến thức cũ.", st["body"]))
    story.append(_p("2.2. Anti-DreamBooth: tấn công đối kháng để bảo vệ", st["h2"]))
    story.append(_p(
        "Kẻ sao chép chỉnh <b>trọng số θ</b> để L <b>nhỏ</b>; người bảo vệ chỉnh <b>tranh</b> (thêm nhiễu δ với "
        "‖δ‖<sub>∞</sub> ≤ η) để L <b>lớn</b>. Nhiễu được tìm bằng PGD: lặp x' ← clip<sub>[x−η, x+η]</sub>(x' + "
        "α·sign(∇<sub>x'</sub>L)). Vì mô hình thật của kẻ sao chép chưa tồn tại lúc bảo vệ, ta dùng mô hình "
        "<i>đóng thế</i> (surrogate):", st["body"]))
    story += _bullets([
        "<b>FSMG</b>: huấn luyện xong một DreamBooth trên tranh sạch rồi tối ưu nhiễu trên mô hình cố định đó.",
        "<b>ASPL</b> (dùng trong đồ án): luân phiên (a) cho bản sao mô hình học vài bước trên tranh sạch (tập A), "
        "(b) chạy vài bước PGD trên tập B, (c) cho mô hình chính học vài bước trên tập B đã có nhiễu. Bước (c) mô "
        "phỏng đúng quá trình kẻ sao chép học, nên nhiễu luôn \"đi trước\" mô hình của họ một bước.",
        "Biến thể <b>T-</b> (có mục tiêu) kéo kết quả về một ảnh mục tiêu; <b>E-ASPL</b> tối ưu trên nhiều phiên "
        "bản SD; <b>ASPL-LoRA</b> dùng surrogate LoRA nhẹ hơn.",
    ], st)

    # ------------------------------------------------------------- 3. hệ thống & thiết lập
    story.append(_p("3. Hệ thống và thiết lập thí nghiệm", st["h1"]))
    story.append(_p(
        "Thuật toán tấn công và script DreamBooth được <b>tái sử dụng nguyên trạng</b> từ repo gốc "
        "VinAIResearch/Anti-DreamBooth; hệ thống bổ sung phần tải dữ liệu, điều phối, đánh giá và trực quan hoá, "
        "điều khiển bằng một notebook Google Colab.", st["body"]))
    story.append(_table([
        ["Tập", "Số tranh", "Vai trò"],
        ["A", str(n_a), "Tranh sạch, dùng để mô hình đóng thế học phong cách khi tối ưu nhiễu"],
        ["B", str(n_b), "Tranh được thêm nhiễu bảo vệ; kẻ sao chép học từ tập này (bản sạch và bản đã bảo vệ)"],
        ["C", str(n_c), "Giữ riêng, không bao giờ dùng để học; làm \"đáp án\" khi chấm phong cách"],
    ], st, col_widths=[1.3 * cm, 1.8 * cm, frame_w - 3.1 * cm]))
    story.append(Spacer(1, 8))
    lora = str(conf.get("method", "")).endswith("_lora")
    story.append(_table([
        ["Thông số", "Giá trị"],
        ["Mô hình gốc", escape(_read_model_source(cfg))],
        ["Prompt học", escape(conf.get("instance_prompt", ""))],
        ["Nhiễu: pgd_eps / pgd_alpha", f"{eps} / {conf.get('pgd_alpha')}"],
        ["ASPL: số vòng × (học sạch + PGD + học nhiễu)",
         f"{conf.get('attack_steps')} × ({conf.get('attack_f_steps')} + {conf.get('attack_adv_steps')} + "
         f"{conf.get('attack_f_steps')})"],
        ["Kẻ sao chép", ("DreamBooth-LoRA" if lora else "DreamBooth (tinh chỉnh toàn bộ)")
         + f", {conf.get('db_steps')} bước"],
        ["Ảnh sinh để chấm", f"{len(conf.get('inference_prompts', []))} đề bài × {conf.get('gen_images_per_prompt')} ảnh"
         f" cho mỗi kịch bản"],
    ], st, col_widths=[6.2 * cm, frame_w - 6.2 * cm]))
    story.append(_p("Cách đánh giá", st["h2"]))
    story += _bullets([
        "<b>Độ vô hình của nhiễu</b>: so tập B sạch với tập B đã bảo vệ bằng PSNR, SSIM và LPIPS.",
        "<b>Ba kịch bản sao chép</b> dùng cùng đề bài và cùng số ảnh: SD gốc chưa học (mốc thấp), học từ tranh "
        "sạch (mốc kẻ sao chép thành công), học từ tranh đã bảo vệ.",
        "<b>Giám khảo nhận diện phong cách</b>: đặc trưng CLIP + hồi quy logistic, huấn luyện để phân biệt tranh "
        "của hoạ sĩ với tranh của các hoạ sĩ khác, dùng tranh <i>không</i> thuộc A/B/C. Độ tin cậy: cross-val "
        f"{_pct(judge.get('cv_balanced_acc'))}"
        + (f", nhận đúng {_pct(judge.get('recall_on_set_C'))} tranh thật ở tập C." if "recall_on_set_C" in judge else "."),
        "<b>Điểm bảo vệ</b> = (tỉ lệ<sub>sạch</sub> − tỉ lệ<sub>bảo vệ</sub>) / (tỉ lệ<sub>sạch</sub> − "
        "tỉ lệ<sub>SD gốc</sub>): 100% nghĩa là kẻ sao chép không học thêm được gì so với SD gốc.",
        "Chỉ số phụ: độ giống tranh thật ở tập C (CLIP), độ khớp đề bài (CLIP), BRISQUE (cao = ảnh kém chất lượng).",
    ], st)
    _figure(fig_dir / "1_set_B.png", "Tập B: các bức tranh được bảo vệ (và cũng là tranh kẻ sao chép lấy để học).",
            st, frame_w, 5 * cm, story, num)
    story.append(PageBreak())

    # ------------------------------------------------------------- 4. kết quả
    story.append(_p("4. Kết quả", st["h1"]))
    story.append(_p("4.1. Nhiễu có khó nhận thấy không?", st["h2"]))
    if pert:
        story.append(_table([
            ["PSNR (dB)", "SSIM", "LPIPS", "L∞ (/255)", "Đánh giá"],
            [f"{pert['psnr']:.2f}", f"{pert['ssim']:.4f}", _f(pert.get("lpips"), 4), f"{pert['linf']:.0f}",
             escape(visibility_verdict(pert).split(":")[0])],
        ], st, col_widths=[2.3 * cm, 2 * cm, 2 * cm, 2 * cm, frame_w - 8.3 * cm]))
        story.append(_p(
            "PSNR ≥ 30 dB và SSIM gần 1 cho thấy tranh đã bảo vệ rất gần tranh gốc về mặt điểm ảnh; LPIPS đo mức "
            "khác biệt theo cảm nhận thị giác (càng nhỏ càng khó thấy).", st["caption"]))
    _figure(fig_dir / f"2_clean_vs_protected_{attack}.png",
            "Hàng trên: tranh gốc. Hàng giữa: tranh đã bảo vệ. Hàng dưới: độ lớn của nhiễu, phóng đại 10 lần.",
            st, frame_w, 13 * cm, story, num)

    story.append(_p("4.2. AI còn bắt chước được phong cách không?", st["h2"]))
    rows = [["Kịch bản", "Nhận diện phong cách ↓", "Giống tranh thật (C) ↓", "Khớp đề bài", "BRISQUE ↑",
             "Điểm bảo vệ ↑"]]
    order = [k for k in ("sd_base", "clean") if k in models] + [k for k in models if k not in ("sd_base", "clean")]
    for k in order:
        r = models[k]
        rows.append([_label(k), _pct(r["style_rate"]), _f(r["style_sim_C"]), _f(r["prompt_score"]),
                     _f(r.get("brisque"), 1), _pct(r.get("protection_score")) if k not in ("sd_base", "clean") else "-"])
    story.append(_table(rows, st, col_widths=[4.6 * cm, 2.6 * cm, 2.6 * cm, 2 * cm, 2 * cm, frame_w - 13.8 * cm],
                        highlight_row=len(rows) - 1 if defended_key else None))
    story.append(_p("↓: thấp hơn là tốt cho người bảo vệ; ↑: cao hơn là tốt cho người bảo vệ.", st["caption"]))
    _figure(fig_dir / "3_benchmark" / "style_rate.png",
            "Tỉ lệ ảnh sinh ra bị giám khảo nhận là phong cách của hoạ sĩ.", st, frame_w, 6 * cm, story, num)
    story.append(_box(f"<b>Kết luận:</b> {_verdict(ps)}." + _explain(clean, d, base), st, color="#e6f4ea",
                      border="#1a7f37"))

    grids = sorted(p for p in (fig_dir / "3_benchmark").glob("*.png") if p.name != "style_rate.png") \
        if (fig_dir / "3_benchmark").exists() else []
    if grids:
        story.append(PageBreak())
        story.append(_p("4.3. Ảnh do AI sinh ra (minh chứng trực quan)", st["h2"]))
        story.append(_p("Mỗi hình ứng với một đề bài; mỗi hàng là một kịch bản (SD gốc / học từ tranh sạch / học từ "
                        "tranh đã bảo vệ).", st["body"]))
        for g in grids:
            prompt = g.stem.replace("_", " ")
            _figure(g, f"Đề bài: \"{escape(prompt)}\".", st, frame_w, 10.5 * cm, story, num)

    # tuỳ chọn: độ bền & quét eps
    extra = sorted(exp.glob("benchmark_*.json"))
    rob = [e for e in extra if not e.stem.startswith("benchmark_eps")]
    if rob:
        story.append(_p("4.4. Độ bền trước biến đổi ảnh", st["h2"]))
        rr = [["Kịch bản", "Nhận diện phong cách", "Điểm bảo vệ"]]
        for e in rob:
            for k, r in json.loads(e.read_text())["models"].items():
                if "+" in k:
                    rr.append([escape(_label(k)), _pct(r["style_rate"]), _pct(r.get("protection_score"))])
        story.append(_table(rr, st, col_widths=[9 * cm, 3.5 * cm, frame_w - 12.5 * cm]))
        story.append(_p("Tranh đã bảo vệ bị biến đổi (vd. nén JPEG) trước khi kẻ sao chép đem đi học.", st["caption"]))
    sweep = exp / "eps_sweep.json"
    if sweep.exists():
        story.append(_p("4.5. Đánh đổi giữa độ vô hình và hiệu quả bảo vệ", st["h2"]))
        rows_s = json.loads(sweep.read_text())
        story.append(_table([["pgd_eps", "PSNR (dB)", "LPIPS", "Nhận diện phong cách", "Điểm bảo vệ"]] + [
            [f"{r['eps']:g}", f"{r['psnr']:.2f}", _f(r.get("lpips"), 4), _pct(r["style_rate"]),
             _pct(r.get("protection_score"))] for r in rows_s], st))
        _figure(fig_dir / "4_eps_tradeoff.png", "Nhiễu càng mạnh thì càng dễ thấy nhưng bảo vệ càng tốt.",
                st, frame_w, 7 * cm, story, num)

    # ------------------------------------------------------------- 5. thảo luận
    story.append(_p("5. Thảo luận và hạn chế", st["h1"]))
    lim = []
    if is_quick:
        lim.append("Đây là lần chạy thử nhanh; cần chạy cấu hình đầy đủ để có kết quả chính thức.")
    if pert.get("lpips") is not None and pert["lpips"] > 0.1:
        lim.append(f"LPIPS = {pert['lpips']:.3f}: nhìn tổng thể khó nhận ra nhưng soi kỹ vùng nền phẳng có thể thấy "
                   "hạt nhiễu. Có thể giảm pgd_eps để đổi lấy độ vô hình cao hơn.")
    lim += [
        f"Kết quả được đo trên một hoạ sĩ ({escape(str(artist))}), một lần chạy và {d.get('n_images', '?')} ảnh "
        "cho mỗi kịch bản; nên lặp lại với nhiều hoạ sĩ/seed để có độ tin cậy thống kê.",
        "Kẻ sao chép giả lập dùng cùng phiên bản SD với lúc tạo nhiễu; khi kẻ sao chép dùng phiên bản khác, hiệu quả "
        "có thể giảm (E-ASPL được đề xuất cho trường hợp này).",
        "Giám khảo là một bộ phân loại tự động; nên bổ sung đánh giá của người xem để khẳng định kết luận.",
    ]
    if not rob:
        lim.append("Chưa kiểm tra độ bền trước nén JPEG/làm mờ (phần tuỳ chọn A của hệ thống).")
    story += _bullets(lim, st)

    story.append(_p("6. Kết luận", st["h1"]))
    story.append(_p(
        f"Hệ thống áp dụng thuật toán {escape(attack.upper())} của Anti-DreamBooth cho tranh chân dung. Trong thí "
        f"nghiệm này, nhiễu với ngân sách ±{eps * 127.5:.0f}/255 làm tỉ lệ ảnh mang phong cách hoạ sĩ giảm từ "
        f"{_pct(clean.get('style_rate'))} xuống {_pct(d.get('style_rate'))}, "
        f"{'ngang mức Stable Diffusion chưa học' if ps is not None and ps >= 0.9 else 'so với mức SD gốc ' + _pct(base.get('style_rate'))}"
        f", trong khi tranh đã bảo vệ vẫn gần với tranh gốc (PSNR {pert.get('psnr', float('nan')):.1f} dB).",
        st["body"]))

    story.append(_p("Tài liệu tham khảo", st["h1"]))
    for ref in [
        "T. V. Le, H. Phung, T. H. Nguyen, Q. Dao, N. Tran, A. Tran. <i>Anti-DreamBooth: Protecting users from "
        "personalized text-to-image synthesis</i>. ICCV 2023. Mã nguồn: github.com/VinAIResearch/Anti-DreamBooth.",
        "N. Ruiz và cộng sự. <i>DreamBooth: Fine Tuning Text-to-Image Diffusion Models for Subject-Driven "
        "Generation</i>. CVPR 2023.",
        "R. Rombach và cộng sự. <i>High-Resolution Image Synthesis with Latent Diffusion Models</i>. CVPR 2022.",
        "A. Madry và cộng sự. <i>Towards Deep Learning Models Resistant to Adversarial Attacks</i> (PGD). ICLR 2018.",
        "A. Radford và cộng sự. <i>Learning Transferable Visual Models From Natural Language Supervision</i> "
        "(CLIP). ICML 2021.",
        "Dữ liệu tranh: WikiArt (bản huggan/wikiart trên Hugging Face).",
    ]:
        story += _bullets([ref], st, symbol="–")

    def _footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("DejaVu", 7.5)
        canvas.setFillGray(0.45)
        canvas.drawString(margin, 1.1 * cm, f"ArtGuard · {cfg.experiment_name} · {attack}")
        canvas.drawRightString(A4[0] - margin, 1.1 * cm, f"Trang {doc.page}")
        canvas.restoreState()

    doc = SimpleDocTemplate(str(out_path), pagesize=A4, leftMargin=margin, rightMargin=margin, topMargin=margin,
                            bottomMargin=margin, title="Báo cáo ArtGuard", author=author or "ArtGuard")
    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    print(f">>> Đã tạo báo cáo: {out_path}")
    return out_path


def _explain(clean: Dict, d: Dict, base: Dict) -> str:
    parts = []
    if d.get("style_sim_C") is not None and clean.get("style_sim_C") is not None:
        parts.append(f" Độ giống tranh thật ở tập C giảm từ {clean['style_sim_C']:.3f} xuống {d['style_sim_C']:.3f}")
        if base.get("style_sim_C") is not None:
            parts[-1] += f" (SD gốc: {base['style_sim_C']:.3f})"
        parts[-1] += "."
    if d.get("brisque") is not None and clean.get("brisque") is not None and d["brisque"] > clean["brisque"]:
        parts.append(f" Ảnh sinh ra cũng kém chất lượng hơn rõ rệt (BRISQUE {clean['brisque']:.1f} → {d['brisque']:.1f}).")
    return "".join(parts)


def _read_model_source(cfg: ArtGuardConfig) -> str:
    f = cfg.base_model_dir / "SOURCE.txt"
    return f.read_text().strip() if f.exists() else (cfg.model_candidates[0] if cfg.model_candidates else "?")


if __name__ == "__main__":  # python -m artguard.report <exp_dir>
    import sys

    exp_dir = Path(sys.argv[1])
    c = ArtGuardConfig.load(exp_dir / "config.json")
    c.work_dir, c.experiment_name = str(exp_dir.parent), exp_dir.name
    build_report(c)
