"""Convert Markdown to PDF with proper Chinese font support using reportlab CID fonts."""
import markdown
import os
import re

MD_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "project_analysis_and_interview.md")
PDF_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "project_analysis_interview_40Q.pdf")

# ── 读取 Markdown ──
with open(MD_FILE, "r", encoding="utf-8") as f:
    md_text = f.read()

# ── Markdown → HTML ──
html_body = markdown.markdown(md_text, extensions=["tables", "fenced_code", "toc"])

# ── 用 reportlab 直接构建 PDF（CID中文字体 + 精确控制） ──
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm, cm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.colors import HexColor
from reportlab.lib.enums import TA_LEFT, TA_CENTER
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    Preformatted, HRFlowable, KeepTogether,
)
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont

# 注册中文 CID 字体（reportlab 内置支持，无需外部文件）
pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))

CN_FONT = "STSong-Light"
BLUE_DARK = HexColor("#1a3c6e")
BLUE_MID = HexColor("#2a5a8c")
BLUE_LIGHT = HexColor("#3a6a9c")
GRAY_BG = HexColor("#f5f8fc")

# ── 样式定义 ──
styles = getSampleStyleSheet()

s_h1 = ParagraphStyle("H1_CN", parent=styles["Heading1"],
    fontName=CN_FONT, fontSize=16, leading=22, textColor=BLUE_DARK,
    spaceAfter=6, spaceBefore=18, borderPadding=(0, 0, 4, 0),
    borderWidth=0, borderColor=BLUE_DARK, keepWithNext=True)

s_h2 = ParagraphStyle("H2_CN", parent=styles["Heading2"],
    fontName=CN_FONT, fontSize=13, leading=18, textColor=BLUE_MID,
    spaceAfter=5, spaceBefore=14, keepWithNext=True)

s_h3 = ParagraphStyle("H3_CN", parent=styles["Heading3"],
    fontName=CN_FONT, fontSize=11, leading=15, textColor=BLUE_LIGHT,
    spaceAfter=4, spaceBefore=10, keepWithNext=True)

s_h4 = ParagraphStyle("H4_CN", parent=styles["Heading4"],
    fontName=CN_FONT, fontSize=10, leading=14, textColor=BLUE_LIGHT,
    spaceAfter=3, spaceBefore=8)

s_body = ParagraphStyle("Body_CN", parent=styles["BodyText"],
    fontName=CN_FONT, fontSize=9, leading=14, textColor=HexColor("#222"),
    spaceAfter=4)

s_code = ParagraphStyle("Code_CN", parent=styles["Code"],
    fontName=CN_FONT, fontSize=7.5, leading=10, textColor=HexColor("#333"),
    backColor=HexColor("#f0f4f8"), leftIndent=8, spaceAfter=6,
    borderWidth=0, borderColor=BLUE_MID, borderPadding=6)

s_td = ParagraphStyle("TD_CN", parent=styles["BodyText"],
    fontName=CN_FONT, fontSize=8, leading=11, textColor=HexColor("#222"))

s_th = ParagraphStyle("TH_CN", parent=styles["BodyText"],
    fontName=CN_FONT, fontSize=8, leading=11, textColor=HexColor("#ffffff"),
    alignment=TA_LEFT)

s_li = ParagraphStyle("LI_CN", parent=s_body,
    leftIndent=18, bulletIndent=6, spaceBefore=2, spaceAfter=2)


def esc(text):
    """Escape XML special chars for Paragraph."""
    if not text:
        return ""
    text = str(text)
    text = text.replace("&", "&amp;")
    text = text.replace("<", "&lt;")
    text = text.replace(">", "&gt;")
    return text


def make_para(text, style=s_body):
    """Create a Paragraph with inline bold/code support."""
    # Convert **bold** to <b>bold</b>
    text = re.sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', text)
    # Convert `code` to <font face="Courier">code</font>
    text = re.sub(r'`([^`]+)`', r'<font face="Courier" size="7.5" color="#1a3c6e">\1</font>', text)
    return Paragraph(text, style)


def parse_md_to_elements(md_text):
    """Parse markdown text into reportlab flowable elements."""
    elements = []
    lines = md_text.split("\n")
    i = 0
    in_code_block = False
    code_lines = []
    in_table = False
    table_rows = []

    def flush_table():
        nonlocal table_rows
        if not table_rows:
            return
        # Build table
        ncols = len(table_rows[0])
        col_w = (A4[0] - 5*cm) / ncols
        tdata = []
        for ri, row in enumerate(table_rows):
            st = s_th if ri == 0 else s_td
            tdata.append([make_para(esc(c.strip()), st) for c in row])
        t = Table(tdata, colWidths=[col_w]*ncols, repeatRows=1)
        tstyle = [
            ("BACKGROUND", (0, 0), (-1, 0), BLUE_DARK),
            ("TEXTCOLOR", (0, 0), (-1, 0), HexColor("#ffffff")),
            ("FONTNAME", (0, 0), (-1, -1), CN_FONT),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("GRID", (0, 0), (-1, -1), 0.5, HexColor("#cccccc")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ]
        # Zebra striping
        for ri in range(1, len(table_rows)):
            if ri % 2 == 0:
                tstyle.append(("BACKGROUND", (0, ri), (-1, ri), GRAY_BG))
        t.setStyle(TableStyle(tstyle))
        elements.append(t)
        elements.append(Spacer(1, 6))
        table_rows = []

    def flush_code():
        nonlocal code_lines
        if not code_lines:
            return
        code_text = "\n".join(code_lines)
        code_text = esc(code_text)
        elements.append(Preformatted(code_text, s_code))
        code_lines = []

    while i < len(lines):
        line = lines[i]

        # Code block toggle
        if line.strip().startswith("```"):
            if in_code_block:
                flush_code()
                in_code_block = False
            else:
                if in_table:
                    flush_table()
                    in_table = False
                in_code_block = True
            i += 1
            continue

        if in_code_block:
            code_lines.append(line)
            i += 1
            continue

        # Table row
        if "|" in line and line.strip().startswith("|"):
            stripped = line.strip()
            # Skip separator rows like |---|---|
            if re.match(r'^\|[\s\-:|]+\|$', stripped):
                i += 1
                continue
            cells = [c.strip() for c in stripped.split("|")[1:-1]]
            if cells:
                if not in_table:
                    in_table = True
                table_rows.append(cells)
            i += 1
            continue
        else:
            if in_table:
                flush_table()
                in_table = False

        # Heading
        if line.startswith("####"):
            elements.append(make_para(esc(line.lstrip("#").strip()), s_h4))
        elif line.startswith("###"):
            elements.append(make_para(esc(line.lstrip("#").strip()), s_h3))
        elif line.startswith("##"):
            elements.append(make_para(esc(line.lstrip("#").strip()), s_h2))
        elif line.startswith("# "):
            elements.append(make_para(esc(line.lstrip("#").strip()), s_h1))
        elif line.startswith("---"):
            elements.append(HRFlowable(width="100%", color=HexColor("#cccccc"), thickness=0.5,
                                        spaceBefore=8, spaceAfter=8))
        elif line.startswith("- ") or line.startswith("* "):
            txt = line.lstrip("-* ").strip()
            elements.append(make_para("• " + txt, s_li))
        elif line.startswith("  - ") or line.startswith("  * "):
            txt = line.strip().lstrip("-* ").strip()
            s_li2 = ParagraphStyle("LI2", parent=s_li, leftIndent=32, bulletIndent=20)
            elements.append(make_para("◦ " + txt, s_li2))
        elif line.strip() == "":
            elements.append(Spacer(1, 4))
        else:
            elements.append(make_para(line.strip()))
        i += 1

    if in_table:
        flush_table()
    if in_code_block:
        flush_code()

    return elements


# ── 构建 PDF ──
doc = SimpleDocTemplate(
    PDF_FILE,
    pagesize=A4,
    leftMargin=2.2*cm, rightMargin=2.2*cm,
    topMargin=2*cm, bottomMargin=2*cm,
    title="AI工程项目实战简历与面试宝典",
    author="Project Analysis",
)

print("解析 Markdown ...")
elements = parse_md_to_elements(md_text)
print(f"生成 {len(elements)} 个排版元素 ...")
print("构建 PDF ...")

doc.build(elements)
size_mb = os.path.getsize(PDF_FILE) / (1024 * 1024)
print(f"[OK] PDF 生成成功: {PDF_FILE}")
print(f"     文件大小: {size_mb:.2f} MB")
