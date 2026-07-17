#!/usr/bin/env python3
"""Generate a client-facing review sheet from a preserved-layout translation run."""

from __future__ import annotations

import argparse
import csv
import html
import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any


FIGURE_RE = re.compile(r"\bFig\.\s*(\d+(?:\.\d+)?)", re.IGNORECASE)
CHAPTER_RE = re.compile(r"\bChapter\s+(\d+)(?::\s*(.+))?", re.IGNORECASE)
UPPER_HEADING_RE = re.compile(r"^[A-Z][A-Z0-9 ,:&'().-]{2,80}$")
NUMBER_RE = re.compile(r"\b\d{1,4}\b")
LATIN_WORD_RE = re.compile(r"[A-ZÀ-ÖØ-Þ][A-Za-zÀ-ÖØ-öø-ÿ'’.-]{2,}")

CJK_FONT_CANDIDATES = [
    ("/System/Library/Fonts/Hiragino Sans GB.ttc", 0),
    ("/System/Library/Fonts/STHeiti Medium.ttc", 0),
    ("/System/Library/Fonts/STHeiti Light.ttc", 0),
    ("/System/Library/Fonts/PingFang.ttc", 0),
    ("/Library/Fonts/Arial Unicode.ttf", 0),
    ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 0),
    ("/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc", 0),
    ("/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc", 0),
    ("/usr/share/fonts/opentype/adobe-source-han-sans/SourceHanSansSC-Regular.otf", 0),
]


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def ellipsize(text: str, limit: int = 450) -> str:
    text = normalize(text)
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "..."


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_translations(out_dir: Path) -> dict[str, str]:
    translations: dict[str, str] = {}
    translation_dir = out_dir / "layout" / "translations"
    for path in sorted(translation_dir.glob("u*.json")):
        data = read_json(path)
        unit_id = str(data.get("unit_id") or path.stem)
        translations[unit_id] = str(data.get("translation") or "").strip()
    return translations


def load_frames(out_dir: Path) -> dict[str, dict[str, Any]]:
    frames: dict[str, dict[str, Any]] = {}
    page_dir = out_dir / "layout" / "pages"
    for path in sorted(page_dir.glob("*.json")):
        page_data = read_json(path)
        for frame in page_data.get("frames", []):
            frames[str(frame["id"])] = frame
    return frames


def section_lookup(units: list[dict[str, Any]]) -> dict[str, str]:
    sections: dict[str, str] = {}
    top = "Front Matter"
    sub = ""

    for unit in units:
        text = normalize(str(unit.get("source_text") or ""))
        if not text:
            sections[str(unit["id"])] = top
            continue

        chapter = CHAPTER_RE.search(text)
        if text == "FOREWORD":
            top, sub = "Foreword", ""
        elif text == "BIBLIOGRAPHY":
            top, sub = "Bibliography", ""
        elif text == "INDEX":
            top, sub = "Index", ""
        elif top == "Bibliography" and chapter and len(text) <= 80:
            sub = text
        elif text.startswith("Fig.") and top == "Front Matter":
            sub = "List of Figures"
        elif UPPER_HEADING_RE.match(text) and len(text.split()) <= 6:
            top, sub = text.title(), ""
        elif chapter and len(text) <= 120 and top not in {"Bibliography", "Index"}:
            top, sub = f"Chapter {chapter.group(1)}", chapter.group(2) or ""

        section = top
        if sub:
            section = f"{top} - {sub}"
        sections[str(unit["id"])] = section

    return sections


def rendered_text_for_unit(report: dict[str, Any], unit_id: str) -> str:
    parts: list[str] = []
    for plan in report.get("render_plans", []):
        if unit_id not in plan.get("unit_ids", []):
            continue
        for segment in plan.get("segments", []):
            text = str(segment.get("text") or "").strip()
            if text:
                parts.append(text)
    return "\n".join(parts).strip()


def frame_summary(unit: dict[str, Any], frames: dict[str, dict[str, Any]]) -> str:
    items: list[str] = []
    for frame_id in unit.get("frame_ids", []):
        frame = frames.get(str(frame_id))
        if not frame:
            continue
        bbox = frame.get("bbox") or []
        if len(bbox) == 4:
            bbox_text = ",".join(f"{float(value):.1f}" for value in bbox)
        else:
            bbox_text = ""
        items.append(
            f"{frame_id} role={frame.get('role', '')} font={frame.get('font_size', '')} bbox=[{bbox_text}]"
        )
    return "; ".join(items)


def primary_role(unit: dict[str, Any] | None, frames: dict[str, dict[str, Any]]) -> str:
    if not unit:
        return ""
    roles = [
        str(frames.get(str(frame_id), {}).get("role") or "")
        for frame_id in unit.get("frame_ids", [])
    ]
    roles = [role for role in roles if role]
    return Counter(roles).most_common(1)[0][0] if roles else ""


def number_overlap_ratio(source: str, translation: str) -> float | None:
    source_numbers = set(NUMBER_RE.findall(source))
    target_numbers = set(NUMBER_RE.findall(translation))
    if len(source_numbers) < 3:
        return None
    return len(source_numbers & target_numbers) / len(source_numbers)


def leading_reference_anchor(text: str) -> str:
    text = normalize(text)
    if not text or text.startswith("Fig.") or CHAPTER_RE.search(text):
        return ""
    first_segment = re.split(r"[,.:;\[\]\n]", text, maxsplit=1)[0]
    match = LATIN_WORD_RE.search(first_segment)
    return match.group(0) if match else ""


def year_tokens(text: str) -> set[str]:
    years = set()
    for item in NUMBER_RE.findall(text):
        try:
            value = int(item)
        except ValueError:
            continue
        if 1500 <= value <= 2099:
            years.add(item)
    return years


def classify_issue(
    issue: dict[str, Any],
    unit: dict[str, Any] | None,
    translation: str,
    rendered_text: str,
    section: str,
    role: str,
) -> tuple[str, list[str], str]:
    issue_type = str(issue.get("type") or "unknown")
    source = str(unit.get("source_text") if unit else "")
    flags: list[str] = []

    source_fig = FIGURE_RE.search(source)
    target_fig = re.search(r"(?:图|Fig\.)\s*(\d+(?:\.\d+)?)", translation, re.IGNORECASE)
    if source_fig and (not target_fig or source_fig.group(1) != target_fig.group(1)):
        flags.append("figure-number-mismatch")

    source_chapter = CHAPTER_RE.search(source)
    target_chapter = re.search(r"(?:第\s*)?(\d+)\s*(?:章|:)", translation)
    if source_chapter and (not target_chapter or source_chapter.group(1) != target_chapter.group(1)):
        flags.append("chapter-number-mismatch")

    if source and len(source) <= 60 and len(translation) > max(100, len(source) * 3):
        flags.append("short-source-long-translation")

    if role == "reference" or section.startswith(("Bibliography", "Index")):
        overlap = number_overlap_ratio(source, translation)
        overlap_floor = 0.45 if section.startswith("Index") else 0.35
        if overlap is not None and overlap < overlap_floor:
            flags.append(f"low-number-overlap:{overlap:.0%}")
        anchor = leading_reference_anchor(source)
        if anchor and anchor.lower() not in translation.lower():
            target_latin = set(LATIN_WORD_RE.findall(translation))
            source_latin = set(LATIN_WORD_RE.findall(source))
            if target_latin - source_latin:
                flags.append("leading-anchor-mismatch")
        source_years = year_tokens(source)
        if source_years and not source_years.intersection(year_tokens(translation)):
            flags.append("year-missing-or-shifted")

    if issue_type == "overflow":
        flags.append("not-fully-rendered")
    if not rendered_text and unit is not None:
        flags.append("unit-not-rendered")

    if (
        any(flag.endswith("mismatch") for flag in flags)
        or "short-source-long-translation" in flags
        or "year-missing-or-shifted" in flags
        or any(flag.startswith("low-number-overlap") for flag in flags)
    ):
        severity = "High"
    elif issue_type in {"missing_translation", "genuine_image_overlap_skipped", "complex_background_skipped"}:
        severity = "High"
    elif issue_type in {"overflow", "citation_overflow"}:
        severity = "Medium"
    else:
        severity = "Low"

    guidance = guidance_for(issue_type, unit, flags, section, role)
    return severity, flags, guidance


def guidance_for(
    issue_type: str,
    unit: dict[str, Any] | None,
    flags: list[str],
    section: str,
    role: str,
) -> str:
    source = normalize(str(unit.get("source_text") if unit else ""))
    role_hint = source.lower()

    if (
        any(flag.endswith("mismatch") for flag in flags)
        or "short-source-long-translation" in flags
        or "year-missing-or-shifted" in flags
        or any(flag.startswith("low-number-overlap") for flag in flags)
    ):
        return (
            "Review and correct this unit before client delivery. The translated text appears to belong "
            "to a neighboring figure, heading, or reference entry. Re-translate this unit from the source "
            "ID, then rerender from cache. Preserve figure/chapter numbers, names, and page references exactly."
        )

    if issue_type in {"overflow", "citation_overflow"}:
        if source.startswith("Fig."):
            return (
                "Caption overflow. Shorten the Chinese caption or keep source credit/rights text in English. "
                "For a rerender-only fix, lower the secondary font floor slightly, then inspect this page."
            )
        if section.startswith("Bibliography") or "bibliography" in role_hint or source.startswith("Chapter "):
            return (
                "Bibliography/reference overflow. Prefer preserving author, title, imprint, date, and page data. "
                "If exact fixed layout is required, shorten translated title glosses or use a smaller secondary font."
            )
        if section.startswith("Index") or ("," in source and re.search(r"\d", source) and role == "reference"):
            return (
                "Index/reference overflow. Keep names and page numbers intact; either preserve the source entry "
                "or use a compact Chinese rendering. Index pages often need manual compression."
            )
        return (
            "Body text overflow. Shorten the Chinese sentence slightly, allow a smaller minimum font, or switch "
            "this page to a reflow/manual layout so no translated content is omitted."
        )

    if issue_type in {"genuine_image_overlap_skipped", "complex_background_skipped"}:
        return (
            "The source text overlaps an image or textured background. Manually place the translation, or rerender "
            "with a fill policy only if covering the local background is acceptable."
        )

    if issue_type == "missing_translation":
        return "Translation is missing from cache. Re-run translation for this output folder, then regenerate the sheet."

    return "Review this item manually and confirm the translated PDF matches the intended source content."


def build_rows(out_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    report = read_json(out_dir / "layout_report.json")
    units = read_json(out_dir / "layout" / "units.json")
    unit_map = {str(unit["id"]): unit for unit in units}
    sections = section_lookup(units)
    translations = load_translations(out_dir)
    frames = load_frames(out_dir)

    rows: list[dict[str, Any]] = []
    for number, issue in enumerate(report.get("issues", []), start=1):
        unit_id = str(issue.get("unit_id") or "")
        unit = unit_map.get(unit_id)
        translation = translations.get(unit_id, "")
        rendered_text = rendered_text_for_unit(report, unit_id) if unit_id else ""
        section = sections.get(unit_id, "Unknown")
        role = primary_role(unit, frames)
        severity, flags, guidance = classify_issue(
            issue, unit, translation, rendered_text, section, role
        )
        rows.append(
            {
                "No.": number,
                "Severity": severity,
                "Issue Type": str(issue.get("type") or ""),
                "Section": section,
                "Pages": ", ".join(str(page) for page in issue.get("pages", [])),
                "Unit ID": unit_id,
                "Role": role,
                "Frame Details": frame_summary(unit, frames) if unit else "",
                "Source Text": normalize(str(unit.get("source_text") if unit else "")),
                "Full Translation": translation,
                "Rendered Text In PDF": rendered_text or "(not rendered as a separate unit in the fixed-layout PDF)",
                "Omitted / Remaining Text": str(issue.get("remaining_preview") or ""),
                "Remaining Characters": str(issue.get("remaining_characters") or ""),
                "Minimum Scale": str(issue.get("minimum_scale") or issue.get("minimum_font_size") or ""),
                "QA Flags": ", ".join(flags),
                "Recommended Action": guidance,
            }
        )
    return rows, report


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "No.",
        "Severity",
        "Issue Type",
        "Section",
        "Pages",
        "Unit ID",
        "Role",
        "Frame Details",
        "Source Text",
        "Full Translation",
        "Rendered Text In PDF",
        "Omitted / Remaining Text",
        "Remaining Characters",
        "Minimum Scale",
        "QA Flags",
        "Recommended Action",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path: Path, rows: list[dict[str, Any]], report: dict[str, Any], title: str) -> None:
    counts = Counter(row["Severity"] for row in rows)
    lines = [
        f"# {title}",
        "",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "",
        "## Summary",
        "",
        f"- Translated PDF: `{report.get('output_pdf', '')}`",
        f"- Source PDF: `{report.get('input_pdf', '')}`",
        f"- Structural checks: {'passed' if report.get('structural', {}).get('structural_checks_passed') else 'failed'}",
        f"- Units rendered: {report.get('translated_units')}/{report.get('unit_count')}",
        f"- Issue count: {len(rows)}",
        f"- Severity: High {counts.get('High', 0)}, Medium {counts.get('Medium', 0)}, Low {counts.get('Low', 0)}",
        "",
        "## Client Guidance",
        "",
        "These items identify places where the fixed-layout compositor could not safely place all translated text, or where automated QA detected likely source/target alignment risk. The translated PDF preserves page count, geometry, links, and table of contents, but the items below should be reviewed before final publication.",
        "",
    ]

    for row in rows:
        lines.extend(
            [
                f"## Issue {row['No.']} - {row['Severity']} - Page {row['Pages']}",
                "",
                f"- Type: `{row['Issue Type']}`",
                f"- Section: {row['Section']}",
                f"- Unit ID: `{row['Unit ID']}`",
                f"- Role: {row['Role'] or '(unknown)'}",
                f"- QA Flags: {row['QA Flags'] or '(none)'}",
                f"- Remaining characters: {row['Remaining Characters'] or '0'}",
                f"- Minimum scale/font: {row['Minimum Scale'] or '(n/a)'}",
                "",
                "**Source text**",
                "",
                row["Source Text"] or "(empty)",
                "",
                "**Full Chinese translation**",
                "",
                row["Full Translation"] or "(missing)",
                "",
                "**Rendered text in PDF**",
                "",
                row["Rendered Text In PDF"],
                "",
                "**Omitted / remaining text**",
                "",
                row["Omitted / Remaining Text"] or "(none recorded)",
                "",
                "**Recommended action**",
                "",
                row["Recommended Action"],
                "",
                "**Frame details**",
                "",
                row["Frame Details"] or "(not available)",
                "",
            ]
        )

    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def html_block(text: str) -> str:
    return html.escape(text or "").replace("\n", "<br>")


def write_html(path: Path, rows: list[dict[str, Any]], report: dict[str, Any], title: str) -> None:
    counts = Counter(row["Severity"] for row in rows)
    cards = []
    for row in rows:
        cards.append(
            f"""
            <section class="issue severity-{html.escape(row['Severity'].lower())}">
              <h2>Issue {row['No.']} · {html.escape(row['Severity'])} · Page {html.escape(row['Pages'])}</h2>
              <dl>
                <dt>Type</dt><dd>{html.escape(row['Issue Type'])}</dd>
                <dt>Section</dt><dd>{html.escape(row['Section'])}</dd>
                <dt>Unit</dt><dd><code>{html.escape(row['Unit ID'])}</code></dd>
                <dt>Role</dt><dd>{html.escape(row['Role'] or '(unknown)')}</dd>
                <dt>QA flags</dt><dd>{html.escape(row['QA Flags'] or '(none)')}</dd>
                <dt>Remaining</dt><dd>{html.escape(row['Remaining Characters'] or '0')} chars; scale/font {html.escape(row['Minimum Scale'] or '(n/a)')}</dd>
              </dl>
              <h3>Source text</h3>
              <p>{html_block(row['Source Text'])}</p>
              <h3>Full Chinese translation</h3>
              <p lang="zh-Hans">{html_block(row['Full Translation'])}</p>
              <h3>Rendered text in PDF</h3>
              <p lang="zh-Hans">{html_block(row['Rendered Text In PDF'])}</p>
              <h3>Omitted / remaining text</h3>
              <p lang="zh-Hans">{html_block(row['Omitted / Remaining Text'] or '(none recorded)')}</p>
              <h3>Recommended action</h3>
              <p>{html_block(row['Recommended Action'])}</p>
              <details><summary>Frame details</summary><p>{html_block(row['Frame Details'])}</p></details>
            </section>
            """
        )

    body = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>{html.escape(title)}</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 32px; color: #17202a; line-height: 1.45; }}
    h1 {{ margin-bottom: 4px; }}
    .meta {{ color: #5d6d7e; margin-top: 0; }}
    .summary {{ display: grid; grid-template-columns: repeat(4, minmax(120px, 1fr)); gap: 12px; margin: 24px 0; }}
    .summary div {{ border: 1px solid #d6dbdf; border-radius: 6px; padding: 10px 12px; }}
    .summary strong {{ display: block; font-size: 22px; color: #17202a; }}
    .issue {{ border-top: 4px solid #85929e; padding: 18px 0 24px; page-break-inside: avoid; }}
    .severity-high {{ border-top-color: #c0392b; }}
    .severity-medium {{ border-top-color: #d68910; }}
    .severity-low {{ border-top-color: #2874a6; }}
    dl {{ display: grid; grid-template-columns: 150px 1fr; gap: 4px 12px; }}
    dt {{ font-weight: 700; color: #34495e; }}
    dd {{ margin: 0; }}
    h3 {{ margin-bottom: 4px; font-size: 15px; color: #2c3e50; }}
    p {{ margin-top: 0; }}
    code {{ background: #f4f6f7; padding: 1px 4px; border-radius: 4px; }}
    @media print {{ body {{ margin: 18mm; }} .issue {{ page-break-inside: avoid; }} }}
  </style>
</head>
<body>
  <h1>{html.escape(title)}</h1>
  <p class="meta">Generated {datetime.now().strftime('%Y-%m-%d %H:%M')}</p>
  <div class="summary">
    <div><span>Issues</span><strong>{len(rows)}</strong></div>
    <div><span>High</span><strong>{counts.get('High', 0)}</strong></div>
    <div><span>Medium</span><strong>{counts.get('Medium', 0)}</strong></div>
    <div><span>Structural Checks</span><strong>{'Passed' if report.get('structural', {}).get('structural_checks_passed') else 'Failed'}</strong></div>
  </div>
  <p>The translated PDF preserves page count, geometry, links, and table of contents. Review the items below before final publication or use them as the client-facing exception sheet.</p>
  {''.join(cards)}
</body>
</html>
"""
    path.write_text(body, encoding="utf-8")


def register_pdf_font() -> str:
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.cidfonts import UnicodeCIDFont
    from reportlab.pdfbase.ttfonts import TTFont

    for font_path, subfont_index in CJK_FONT_CANDIDATES:
        path = Path(font_path)
        if not path.exists():
            continue
        try:
            font_name = "IssueSheetCJK"
            pdfmetrics.registerFont(TTFont(font_name, str(path), subfontIndex=subfont_index))
            return font_name
        except Exception:
            continue

    font_name = "STSong-Light"
    pdfmetrics.registerFont(UnicodeCIDFont(font_name))
    return font_name


def pdf_paragraph(text: str) -> str:
    return html.escape(text or "").replace("\n", "<br/>")


def write_pdf(path: Path, rows: list[dict[str, Any]], report: dict[str, Any], title: str) -> None:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    font_name = register_pdf_font()
    doc = SimpleDocTemplate(
        str(path),
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title=title,
    )
    body = ParagraphStyle(
        "body",
        fontName=font_name,
        fontSize=9.4,
        leading=13,
        wordWrap="CJK",
        splitLongWords=True,
    )
    small = ParagraphStyle("small", parent=body, fontSize=8, leading=11, textColor=colors.HexColor("#34495e"))
    table_text = ParagraphStyle(
        "table_text",
        parent=body,
        fontSize=7.8,
        leading=9.6,
        textColor=colors.HexColor("#17202a"),
    )
    table_label = ParagraphStyle(
        "table_label",
        parent=table_text,
        textColor=colors.HexColor("#34495e"),
    )
    h1 = ParagraphStyle("h1", parent=body, fontSize=17, leading=22, spaceAfter=8)
    h2 = ParagraphStyle("h2", parent=body, fontSize=13, leading=17, spaceBefore=10, spaceAfter=6)
    h3 = ParagraphStyle("h3", parent=body, fontSize=10.5, leading=14, spaceBefore=6, spaceAfter=3, textColor=colors.HexColor("#2c3e50"))

    counts = Counter(row["Severity"] for row in rows)
    story = [
        Paragraph(pdf_paragraph(title), h1),
        Paragraph(f"Generated {datetime.now().strftime('%Y-%m-%d %H:%M')}", small),
        Spacer(1, 5 * mm),
        Table(
            [
                [
                    Paragraph("Issues", table_label),
                    Paragraph(str(len(rows)), table_text),
                    Paragraph("High", table_label),
                    Paragraph(str(counts.get("High", 0)), table_text),
                ],
                [
                    Paragraph("Medium", table_label),
                    Paragraph(str(counts.get("Medium", 0)), table_text),
                    Paragraph("Structural checks", table_label),
                    Paragraph(
                        "Passed"
                        if report.get("structural", {}).get("structural_checks_passed")
                        else "Failed",
                        table_text,
                    ),
                ],
                [
                    Paragraph("Units rendered", table_label),
                    Paragraph(
                        f"{report.get('translated_units')}/{report.get('unit_count')}",
                        table_text,
                    ),
                    Paragraph("PDF", table_label),
                    Paragraph(pdf_paragraph(str(report.get("output_pdf", ""))), table_text),
                ],
            ],
            colWidths=[32 * mm, 26 * mm, 38 * mm, 74 * mm],
            style=TableStyle(
                [
                    ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#ccd1d1")),
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f4f6f7")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("FONTNAME", (0, 0), (-1, -1), font_name),
                    ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                    ("LEADING", (0, 0), (-1, -1), 11),
                    ("LEFTPADDING", (0, 0), (-1, -1), 4),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ]
            ),
        ),
        Spacer(1, 6 * mm),
        Paragraph(
            "These items identify places where the fixed-layout compositor could not safely place all translated text, or where automated QA detected likely source/target alignment risk.",
            body,
        ),
    ]

    for row in rows:
        severity_color = {
            "High": colors.HexColor("#c0392b"),
            "Medium": colors.HexColor("#d68910"),
            "Low": colors.HexColor("#2874a6"),
        }.get(row["Severity"], colors.HexColor("#566573"))
        severity_cell = ParagraphStyle(
            f"severity_{row['No.']}",
            parent=table_text,
            textColor=severity_color,
        )
        story.extend(
            [
                PageBreak(),
                Paragraph(
                    pdf_paragraph(f"Issue {row['No.']} - {row['Severity']} - Page {row['Pages']}"),
                    h2,
                ),
                Table(
                    [
                        [
                            Paragraph("Type", table_label),
                            Paragraph(pdf_paragraph(row["Issue Type"]), severity_cell),
                            Paragraph("Section", table_label),
                            Paragraph(pdf_paragraph(row["Section"]), table_text),
                        ],
                        [
                            Paragraph("Unit", table_label),
                            Paragraph(pdf_paragraph(row["Unit ID"]), table_text),
                            Paragraph("Role", table_label),
                            Paragraph(pdf_paragraph(row["Role"]), table_text),
                        ],
                        [
                            Paragraph("Flags", table_label),
                            Paragraph(pdf_paragraph(row["QA Flags"] or "(none)"), table_text),
                            Paragraph("Remaining", table_label),
                            Paragraph(
                                pdf_paragraph(f"{row['Remaining Characters'] or '0'} chars"),
                                table_text,
                            ),
                        ],
                    ],
                    colWidths=[22 * mm, 66 * mm, 24 * mm, 62 * mm],
                    style=TableStyle(
                        [
                            ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#ccd1d1")),
                            ("FONTNAME", (0, 0), (-1, -1), font_name),
                            ("FONTSIZE", (0, 0), (-1, -1), 8),
                            ("LEADING", (0, 0), (-1, -1), 10),
                            ("VALIGN", (0, 0), (-1, -1), "TOP"),
                            ("LEFTPADDING", (0, 0), (-1, -1), 4),
                            ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                        ]
                    ),
                ),
                Paragraph("Source text", h3),
                Paragraph(pdf_paragraph(row["Source Text"] or "(empty)"), body),
                Paragraph("Full Chinese translation", h3),
                Paragraph(pdf_paragraph(row["Full Translation"] or "(missing)"), body),
                Paragraph("Rendered text in PDF", h3),
                Paragraph(pdf_paragraph(row["Rendered Text In PDF"]), body),
                Paragraph("Omitted / remaining text", h3),
                Paragraph(pdf_paragraph(row["Omitted / Remaining Text"] or "(none recorded)"), body),
                Paragraph("Recommended action", h3),
                Paragraph(pdf_paragraph(row["Recommended Action"]), body),
                Paragraph("Frame details", h3),
                Paragraph(pdf_paragraph(row["Frame Details"] or "(not available)"), small),
            ]
        )

    def draw_footer(canvas: Any, document: SimpleDocTemplate) -> None:
        canvas.saveState()
        canvas.setFont(font_name, 8)
        canvas.setFillColor(colors.HexColor("#7f8c8d"))
        canvas.drawCentredString(A4[0] / 2, 8 * mm, str(document.page))
        canvas.restoreState()

    doc.build(story, onFirstPage=draw_footer, onLaterPages=draw_footer)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a client-facing issue sheet from layout_report.json."
    )
    parser.add_argument("out_dir", type=Path, help="Translation output directory.")
    parser.add_argument(
        "--title",
        default="Translation Layout Issue Sheet",
        help="Report title.",
    )
    parser.add_argument(
        "--prefix",
        default="client_issue_sheet",
        help="Output filename prefix. Default: client_issue_sheet",
    )
    parser.add_argument("--no-pdf", action="store_true", help="Skip PDF issue-sheet generation.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    out_dir = args.out_dir
    if not (out_dir / "layout_report.json").exists():
        raise SystemExit(f"Missing layout_report.json in {out_dir}")
    if not (out_dir / "layout" / "units.json").exists():
        raise SystemExit(f"Missing layout/units.json in {out_dir}")

    rows, report = build_rows(out_dir)
    csv_path = out_dir / f"{args.prefix}.csv"
    md_path = out_dir / f"{args.prefix}.md"
    html_path = out_dir / f"{args.prefix}.html"
    pdf_path = out_dir / f"{args.prefix}.pdf"
    write_csv(csv_path, rows)
    write_markdown(md_path, rows, report, args.title)
    write_html(html_path, rows, report, args.title)
    if not args.no_pdf:
        write_pdf(pdf_path, rows, report, args.title)

    counts = Counter(row["Severity"] for row in rows)
    print(f"wrote {csv_path}")
    print(f"wrote {md_path}")
    print(f"wrote {html_path}")
    if not args.no_pdf:
        print(f"wrote {pdf_path}")
    print(
        f"issues={len(rows)} high={counts.get('High', 0)} "
        f"medium={counts.get('Medium', 0)} low={counts.get('Low', 0)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
