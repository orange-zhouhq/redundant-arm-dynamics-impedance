#!/usr/bin/env python3
"""Publication-grade Markdown to PDF compiler for Chinese/English technical papers.

Uses ReportLab (TrueType CJK fonts) + Matplotlib mathtext (300 DPI display equations)
to render Markdown documents containing:
  - Headings (H1/H2/H3), horizontal rules, metadata, and abstract callouts
  - Display LaTeX equations ($$ ... $$) rendered via Matplotlib mathtext
  - Inline math ($ ... $), bold, italic, and monospace inline code
  - GitHub-Flavored Markdown tables with automatic text wrapping
  - Embedded high-DPI figures with centered captions
  - Running page headers and "Page X / Y" footers
"""
from __future__ import annotations

import argparse
import hashlib
import io
import os
from pathlib import Path
import re

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache_pdf")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    HRFlowable,
    Image,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

# Color palette (academic navy & slate)
NAVY = colors.HexColor("#1B365D")
SLATE = colors.HexColor("#334155")
MUTED = colors.HexColor("#64748B")
LIGHT_BG = colors.HexColor("#F1F5F9")
ROW_ALT = colors.HexColor("#F8FAFC")
BORDER = colors.HexColor("#CBD5E1")
CODE_BG = colors.HexColor("#EEF2F6")


def register_fonts() -> tuple[str, str, str, str, str]:
    """Register Microsoft YaHei (or Linux YaHei-style CJK fallback) + Times New Roman (or Liberation Serif)."""
    cjk_font = "Helvetica"
    for path in (
        "/usr/share/fonts/truetype/microsoft/msyh.ttc",
        "/usr/share/fonts/truetype/microsoft/msyh.ttf",
        "C:/Windows/Fonts/msyh.ttc",
        "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
        "/usr/share/fonts/truetype/arphic/uming.ttc",
    ):
        if Path(path).exists():
            pdfmetrics.registerFont(TTFont("CJKMain", path, subfontIndex=0))
            cjk_font = "CJKMain"
            break

    latin_font = "Times-Roman"
    latin_bold = "Times-Bold"
    for reg_path, bold_path in (
        ("/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf", "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman_Bold.ttf"),
        ("C:/Windows/Fonts/times.ttf", "C:/Windows/Fonts/timesbd.ttf"),
        ("/usr/share/fonts/truetype/liberation2/LiberationSerif-Regular.ttf", "/usr/share/fonts/truetype/liberation2/LiberationSerif-Bold.ttf"),
        ("/usr/share/fonts/truetype/freefont/FreeSerif.ttf", "/usr/share/fonts/truetype/freefont/FreeSerifBold.ttf"),
    ):
        if Path(reg_path).exists():
            pdfmetrics.registerFont(TTFont("LatinMain", reg_path))
            latin_font = "LatinMain"
            if Path(bold_path).exists():
                pdfmetrics.registerFont(TTFont("LatinBold", bold_path))
                latin_bold = "LatinBold"
            else:
                latin_bold = latin_font
            break

    math_sym_font = latin_font
    if Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf").exists():
        pdfmetrics.registerFont(TTFont("MathSymMain", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"))
        math_sym_font = "MathSymMain"

    mono_font = "Courier"
    if Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf").exists():
        pdfmetrics.registerFont(TTFont("MonoMain", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"))
        mono_font = "MonoMain"

    # Use Times-compatible STIX math font for Matplotlib display equations
    plt.rcParams["mathtext.fontset"] = "stix"
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Times New Roman", "Liberation Serif", "DejaVu Serif"]

    return cjk_font, latin_font, latin_bold, math_sym_font, mono_font


def _is_cjk_char(ch: str) -> bool:
    code = ord(ch)
    return (
        (0x4E00 <= code <= 0x9FFF)
        or (0x3400 <= code <= 0x4DBF)
        or (0x3000 <= code <= 0x303F)
        or (0xFF00 <= code <= 0xFFEF)
        or (0x2460 <= code <= 0x2473)
        or code in (0x2014, 0x2026)
    )


def _split_cjk_latin_xml(text: str, latin_font: str) -> str:
    """Wrap contiguous non-CJK runs in <font name=latin_font> so ASCII/digits/math render crisply."""
    if not text:
        return ""
    parts: list[str] = []
    cur_chars: list[str] = []
    cur_is_cjk = _is_cjk_char(text[0])

    def flush(chars: list[str], is_cjk: bool) -> None:
        chunk = _xml_escape("".join(chars))
        if is_cjk:
            parts.append(chunk)
        else:
            parts.append(f'<font name="{latin_font}">{chunk}</font>')

    for ch in text:
        cjk = _is_cjk_char(ch)
        if cjk != cur_is_cjk:
            flush(cur_chars, cur_is_cjk)
            cur_chars = [ch]
            cur_is_cjk = cjk
        else:
            cur_chars.append(ch)
    if cur_chars:
        flush(cur_chars, cur_is_cjk)
    return "".join(parts)


def _xml_escape(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _inline_math_to_rl(expr: str) -> str:
    """Convert inline LaTeX math into clean Unicode + ReportLab <sub>/<sup> markup."""
    s = expr.strip()
    s = s.replace(r"\;", " ").replace(r"\,", " ").replace(r"\!", "")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\operatorname\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathbb\{R\}", "ℝ", s)
    s = re.sub(r"\\dot\{([a-zA-Z])\}", lambda m: m.group(1) + "\u0307", s)
    s = re.sub(r"\\ddot\{([a-zA-Z])\}", lambda m: m.group(1) + "\u0308", s)

    replacements = [
        (r"\lambda", "λ"),
        (r"\Sigma", "Σ"),
        (r"\sigma", "σ"),
        (r"\tau", "τ"),
        (r"\pi", "π"),
        (r"\omega", "ω"),
        (r"\kappa", "κ"),
        (r"\delta", "δ"),
        (r"\Delta", "Δ"),
        (r"\varepsilon", "ε"),
        (r"\epsilon", "ε"),
        (r"\pm", "±"),
        (r"\cdot", "·"),
        (r"\times", "×"),
        (r"\le", "≤"),
        (r"\ge", "≥"),
        (r"\preceq", "⪯"),
        (r"\succeq", "⪰"),
        (r"\succ", "≻"),
        (r"\in", "∈"),
        (r"\sim", "~"),
        (r"\circ", "°"),
        (r"\dots", "…"),
        (r"\approx", "≈"),
        (r"\neq", "≠"),
        (r"\sum", "Σ"),
        (r"\max", "max"),
        (r"\min", "min"),
        (r"\tanh", "tanh"),
        (r"\exp", "exp"),
        (r"\tr", "tr"),
        (r"\diag", "diag"),
        (r"\big", ""),
        (r"\Big", ""),
        (r"\left", ""),
        (r"\right", ""),
        ("--", "–"),
    ]
    for k, v in replacements:
        s = s.replace(k, v)

    # Escape XML before inserting <sub>/<sup>
    s = _xml_escape(s)
    # Braced subscripts/superscripts
    s = re.sub(r"_\{([^}]+)\}", r"<sub>\1</sub>", s)
    s = re.sub(r"\^\{([^}]+)\}", r"<sup>\1</sup>", s)
    # Single-char subscripts/superscripts
    s = re.sub(r"_([A-Za-z0-9+\-])", r"<sub>\1</sub>", s)
    s = re.sub(r"\^([A-Za-z0-9+\-°T])", r"<sup>\1</sup>", s)
    s = s.replace("{", "").replace("}", "")
    return s


_MATH_FALLBACK_CHARS = set("⪯≻⪰∈ℝ①②③→")


def _wrap_math_fallback_chars(xml_text: str, math_sym_font: str) -> str:
    """Wrap rare Unicode math operators not in LiberationSerif/Times with math_sym_font."""
    out: list[str] = []
    for ch in xml_text:
        if ch in _MATH_FALLBACK_CHARS:
            out.append(f'<font name="{math_sym_font}">{ch}</font>')
        else:
            out.append(ch)
    return "".join(out)


def md_inline_to_rl(
    text: str,
    mono_font: str,
    latin_font: str = "LatinMain",
    latin_bold: str = "LatinBold",
    math_sym_font: str = "MathSymMain",
) -> str:
    """Convert inline Markdown (bold, italic, math, code) to ReportLab Paragraph XML."""

    def render_atoms(s: str, is_bold: bool) -> str:
        l_font = latin_bold if is_bold else latin_font
        tokens: list[tuple[str, str]] = []
        pattern = re.compile(r"(`[^`]+`|\$[^$]+\$)")
        pos = 0
        for m in pattern.finditer(s):
            if m.start() > pos:
                tokens.append(("text", s[pos : m.start()]))
            tok = m.group(0)
            if tok.startswith("`"):
                tokens.append(("code", tok[1:-1]))
            else:
                tokens.append(("math", tok[1:-1]))
            pos = m.end()
        if pos < len(s):
            tokens.append(("text", s[pos:]))

        out: list[str] = []
        for kind, val in tokens:
            if kind == "code":
                out.append(f'<font name="{mono_font}" size="8.4" color="#0F172A">{_xml_escape(val)}</font>')
            elif kind == "math":
                math_xml = _wrap_math_fallback_chars(_inline_math_to_rl(val), math_sym_font)
                out.append(f'<font name="{l_font}">{math_xml}</font>')
            else:
                # Handle *italic* within plain text
                it_parts = re.split(r"(\*[^*]+\*)", val)
                for part in it_parts:
                    if not part:
                        continue
                    if part.startswith("*") and part.endswith("*") and len(part) > 2:
                        out.append(f'<font color="#334155">{_split_cjk_latin_xml(part[1:-1], l_font)}</font>')
                    else:
                        out.append(_split_cjk_latin_xml(part, l_font))
        return "".join(out)

    # Split outer **bold** spans first so bold can wrap `code` and $math$ cleanly
    bold_parts = re.split(r"(\*\*.*?\*\*)", text)
    rendered: list[str] = []
    for bp in bold_parts:
        if not bp:
            continue
        if bp.startswith("**") and bp.endswith("**") and len(bp) > 4:
            rendered.append(f'<font color="#0F172A">{render_atoms(bp[2:-2], is_bold=True)}</font>')
        else:
            rendered.append(render_atoms(bp, is_bold=False))
    return "".join(rendered)


def _sanitize_display_math_for_mathtext(latex: str) -> str:
    """Adapt LaTeX display math for Matplotlib's built-in mathtext parser."""
    s = latex.strip()
    # Replace \begin{bmatrix} ... \end{bmatrix} with parenthesized matrix-like form
    def _bmatrix_repl(m: re.Match) -> str:
        inner = m.group(1).strip()
        rows = [r.strip() for r in inner.split(r"\\")]
        if len(rows) == 1:
            return r"\left[" + rows[0].replace("&", r",\;") + r"\right]"
        # Multi-row: render as clean bracketed row-separated form
        row_strs = [r.replace("&", r"\;\;") for r in rows]
        return r"\left[\," + r"\;;\;".join(row_strs) + r"\,\right]"

    s = re.sub(r"\\begin\{bmatrix\}(.*?)\\end\{bmatrix\}", _bmatrix_repl, s, flags=re.DOTALL)
    s = re.sub(r"\\operatorname\{([^}]+)\}", r"\\mathrm{\1}", s)
    s = re.sub(r"\\text\{([^}]+)\}", r"\\mathrm{\1}", s)
    s = s.replace(r"\mathbb{R}", r"\mathrm{R}")
    s = s.replace(r"\qquad", r"\;\;\;\;")
    s = s.replace(r"\quad", r"\;\;")
    s = s.replace(r"\big(", "(").replace(r"\big)", ")")
    s = s.replace(r"\Big(", "(").replace(r"\Big)", ")")
    s = s.replace(r"\Big[", "[").replace(r"\Big]", "]")
    s = s.replace(r"\big\|", r"\|").replace(r"\Big\|", r"\|")
    s = s.replace(r"\!", "")
    return s


def render_display_equation(latex: str, max_width_pt: float) -> Image | None:
    """Render a display LaTeX equation to an in-memory 300 DPI PNG Image flowable."""
    cleaned = _sanitize_display_math_for_mathtext(latex)
    try:
        fig = plt.figure(figsize=(8.0, 0.9), dpi=300)
        fig.patch.set_alpha(0.0)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.axis("off")
        ax.text(0.5, 0.5, f"${cleaned}$", fontsize=11.5, ha="center", va="center", color="#0F172A")
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=300, bbox_inches="tight", pad_inches=0.06, transparent=True)
        plt.close(fig)
        buf.seek(0)
        im = PILImage.open(buf)
        w_px, h_px = im.size
        # Convert 300 DPI pixels to PDF points (72 pt/in), scaled slightly for crispness
        scale = 72.0 / 300.0 * 0.92
        w_pt = w_px * scale
        h_pt = h_px * scale
        if w_pt > max_width_pt:
            ratio = max_width_pt / w_pt
            w_pt *= ratio
            h_pt *= ratio
        buf.seek(0)
        img = Image(buf, width=w_pt, height=h_pt)
        img.hAlign = "CENTER"
        return img
    except Exception:
        plt.close("all")
        return None


class PaperCanvas(canvas.Canvas):
    """Canvas subclass that draws academic running header and 'Page X / Y' footer."""

    def __init__(self, *args, doc_title: str = "", font_name: str = "CJKMain", latin_font: str = "LatinMain", **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states: list[dict] = []
        self._doc_title = doc_title
        self._font_name = font_name
        self._latin_font = latin_font

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        total = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self._draw_header_footer(total)
            super().showPage()
        super().save()

    def _draw_header_footer(self, total_pages: int):
        page_num = self._pageNumber
        width, height = A4
        self.saveState()
        self.setFillColor(MUTED)
        if page_num > 1:
            self.setFont(self._font_name, 8)
            self.drawString(20 * mm, height - 13 * mm, self._doc_title)
            self.setStrokeColor(BORDER)
            self.setLineWidth(0.5)
            self.line(20 * mm, height - 15 * mm, width - 20 * mm, height - 15 * mm)
        self.setFont(self._latin_font, 8.5)
        self.drawCentredString(width / 2.0, 11 * mm, f"- {page_num} / {total_pages} -")
        self.restoreState()


def build_pdf(md_path: Path, pdf_path: Path) -> None:
    cjk_font, latin_font, latin_bold, math_sym_font, mono_font = register_fonts()
    base_dir = md_path.parent
    lines = md_path.read_text(encoding="utf-8").splitlines()

    styles = getSampleStyleSheet()
    s_title = ParagraphStyle(
        "PaperTitle",
        parent=styles["Title"],
        fontName=cjk_font,
        fontSize=15.5,
        leading=22.0,
        textColor=NAVY,
        alignment=TA_CENTER,
        wordWrap="CJK",
        spaceAfter=8,
    )
    s_meta = ParagraphStyle(
        "PaperMeta",
        parent=styles["Normal"],
        fontName=cjk_font,
        fontSize=9.0,
        leading=13.5,
        textColor=MUTED,
        alignment=TA_CENTER,
        wordWrap="CJK",
        spaceAfter=3,
    )
    s_h2 = ParagraphStyle(
        "PaperH2",
        parent=styles["Heading2"],
        fontName=cjk_font,
        fontSize=12.2,
        leading=17.0,
        textColor=NAVY,
        wordWrap="CJK",
        spaceBefore=11,
        spaceAfter=4,
        keepWithNext=True,
    )
    s_h3 = ParagraphStyle(
        "PaperH3",
        parent=styles["Heading3"],
        fontName=cjk_font,
        fontSize=10.6,
        leading=15.0,
        textColor=SLATE,
        wordWrap="CJK",
        spaceBefore=8,
        spaceAfter=3.5,
        keepWithNext=True,
    )
    s_body = ParagraphStyle(
        "PaperBody",
        parent=styles["Normal"],
        fontName=cjk_font,
        fontSize=9.5,
        leading=15.0,
        textColor=colors.HexColor("#1E293B"),
        alignment=TA_LEFT,
        wordWrap="CJK",
        spaceAfter=5,
    )
    s_list = ParagraphStyle(
        "PaperList",
        parent=s_body,
        leftIndent=14,
        firstLineIndent=-10,
        spaceAfter=3.5,
    )
    s_caption = ParagraphStyle(
        "PaperCaption",
        parent=styles["Normal"],
        fontName=cjk_font,
        fontSize=8.4,
        leading=12.5,
        textColor=MUTED,
        alignment=TA_LEFT,
        wordWrap="CJK",
        leftIndent=8,
        rightIndent=8,
        spaceBefore=2,
        spaceAfter=8,
    )
    s_th = ParagraphStyle(
        "TableHeader",
        parent=styles["Normal"],
        fontName=cjk_font,
        fontSize=8.3,
        leading=11.5,
        textColor=colors.white,
        alignment=TA_CENTER,
        wordWrap="CJK",
    )
    s_td = ParagraphStyle(
        "TableCell",
        parent=styles["Normal"],
        fontName=cjk_font,
        fontSize=8.1,
        leading=11.5,
        textColor=colors.HexColor("#1E293B"),
        alignment=TA_LEFT,
        wordWrap="CJK",
    )

    page_w, _ = A4
    usable_w = page_w - 40 * mm

    story: list = []
    doc_title = "冗余机械臂双链物理一致动力学辨识全过程指南"
    i = 0
    n = len(lines)
    in_meta_block = True

    while i < n:
        line = lines[i].rstrip()
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        # Horizontal rule
        if stripped == "---":
            in_meta_block = False
            story.append(Spacer(1, 3))
            story.append(HRFlowable(width="100%", thickness=0.6, color=BORDER, spaceAfter=6))
            i += 1
            continue

        # H1 Title
        if stripped.startswith("# "):
            title_txt = stripped[2:].strip()
            story.append(Paragraph(md_inline_to_rl(title_txt, mono_font), s_title))
            i += 1
            continue

        # H2 Section
        if stripped.startswith("## "):
            in_meta_block = False
            h_txt = stripped[3:].strip()
            story.append(Paragraph(md_inline_to_rl(h_txt, mono_font), s_h2))
            story.append(HRFlowable(width="100%", thickness=0.5, color=NAVY, spaceAfter=4))
            i += 1
            continue

        # H3 Subsection
        if stripped.startswith("### "):
            in_meta_block = False
            h_txt = stripped[4:].strip()
            story.append(Paragraph(md_inline_to_rl(h_txt, mono_font), s_h3))
            i += 1
            continue

        # Display Math block $$ ... $$
        if stripped.startswith("$$"):
            math_lines = []
            if stripped.endswith("$$") and len(stripped) > 4:
                math_lines.append(stripped[2:-2])
                i += 1
            else:
                if len(stripped) > 2:
                    math_lines.append(stripped[2:])
                i += 1
                while i < n and not lines[i].strip().endswith("$$"):
                    math_lines.append(lines[i].strip())
                    i += 1
                if i < n:
                    tail = lines[i].strip()[:-2]
                    if tail:
                        math_lines.append(tail)
                    i += 1
            eq_str = " ".join(math_lines).strip()
            eq_img = render_display_equation(eq_str, usable_w * 0.96)
            if eq_img is not None:
                story.append(Spacer(1, 3))
                story.append(eq_img)
                story.append(Spacer(1, 4))
            else:
                story.append(Paragraph(md_inline_to_rl(f"${eq_str}$", mono_font), s_meta))
            continue

        # Image ![alt](path)
        img_m = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", stripped)
        if img_m:
            rel_path = img_m.group(2).strip()
            img_file = (base_dir / rel_path).resolve()
            if img_file.exists():
                with PILImage.open(img_file) as pil_im:
                    iw, ih = pil_im.size
                target_w = min(usable_w, 162 * mm)
                target_h = target_w * (ih / iw)
                if target_h > 135 * mm:
                    scale = (135 * mm) / target_h
                    target_h *= scale
                    target_w *= scale
                rl_img = Image(str(img_file), width=target_w, height=target_h)
                rl_img.hAlign = "CENTER"
                # Check if next non-empty line is an italic caption (*...*)
                caption_flow = None
                j = i + 1
                while j < n and not lines[j].strip():
                    j += 1
                if j < n and lines[j].strip().startswith("*") and lines[j].strip().endswith("*") and not lines[j].strip().startswith("**"):
                    cap_txt = lines[j].strip()[1:-1]
                    caption_flow = Paragraph(md_inline_to_rl(cap_txt, mono_font), s_caption)
                    i = j + 1
                else:
                    i += 1
                group = [Spacer(1, 4), rl_img]
                if caption_flow is not None:
                    group.append(caption_flow)
                story.append(KeepTogether(group))
                continue
            i += 1
            continue

        # Markdown Table
        if stripped.startswith("|") and i + 1 < n and re.match(r"^\|\s*[:\-| ]+\|$", lines[i + 1].strip()):
            tbl_lines = []
            while i < n and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i].strip())
                i += 1
            header_cells = [c.strip() for c in tbl_lines[0].strip("|").split("|")]
            rows_data = [[Paragraph(md_inline_to_rl(c, mono_font), s_th) for c in header_cells]]
            for rl in tbl_lines[2:]:
                cells = [c.strip() for c in rl.strip("|").split("|")]
                while len(cells) < len(header_cells):
                    cells.append("")
                rows_data.append([Paragraph(md_inline_to_rl(c, mono_font), s_td) for c in cells[: len(header_cells)]])

            n_cols = len(header_cells)
            col_w = [usable_w / n_cols] * n_cols
            if n_cols == 5:
                col_w = [usable_w * 0.19, usable_w * 0.22, usable_w * 0.19, usable_w * 0.18, usable_w * 0.22]
            elif n_cols == 3:
                col_w = [usable_w * 0.24, usable_w * 0.33, usable_w * 0.43]

            tbl = Table(rows_data, colWidths=col_w, repeatRows=1)
            style_cmds = [
                ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ]
            for r_idx in range(1, len(rows_data)):
                if r_idx % 2 == 0:
                    style_cmds.append(("BACKGROUND", (0, r_idx), (-1, r_idx), ROW_ALT))
            tbl.setStyle(TableStyle(style_cmds))
            story.append(Spacer(1, 3))
            story.append(tbl)
            story.append(Spacer(1, 6))
            continue

        # Numbered or bulleted list item
        list_m = re.match(r"^(\d+\.|\-|\*)\s+(.*)$", stripped)
        if list_m:
            marker = list_m.group(1)
            content = list_m.group(2)
            bullet = "•" if marker in ("-", "*") else marker
            story.append(
                Paragraph(
                    f'<font name="{latin_font}">{_xml_escape(bullet)}</font>  {md_inline_to_rl(content, mono_font, latin_font, latin_bold)}',
                    s_list,
                )
            )
            i += 1
            continue

        # Regular paragraph (merge consecutive plain lines)
        para_lines = [stripped]
        i += 1
        while i < n:
            nxt = lines[i].strip()
            if (
                not nxt
                or nxt == "---"
                or nxt.startswith("#")
                or nxt.startswith("$$")
                or nxt.startswith("|")
                or nxt.startswith("![")
                or re.match(r"^(\d+\.|\-|\*)\s+", nxt)
            ):
                break
            para_lines.append(nxt)
            i += 1
        full_para = " ".join(para_lines)
        p_style = s_meta if in_meta_block else s_body
        story.append(Paragraph(md_inline_to_rl(full_para, mono_font), p_style))

    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=A4,
        leftMargin=20 * mm,
        rightMargin=20 * mm,
        topMargin=20 * mm,
        bottomMargin=18 * mm,
        title=doc_title,
        author="Open-Source 7-DOF Dynamics Identification Reference",
    )
    doc.build(
        story,
        canvasmaker=lambda *args, **kw: PaperCanvas(
            *args, doc_title=doc_title, font_name=cjk_font, latin_font=latin_font, **kw
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile Markdown identification guide to publication-grade PDF.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "7dof_dynamics_identification_guide.md",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "7dof_dynamics_identification_guide.pdf",
    )
    args = parser.parse_args()
    build_pdf(args.input, args.output)
    print(f"PDF generated: {args.output} ({args.output.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
