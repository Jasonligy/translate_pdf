from __future__ import annotations

import io
import tempfile
import unittest
from pathlib import Path

import pymupdf as fitz
from PIL import Image

from preserve_layout import (
    build_semantic_units,
    build_translation_batches,
    compose_preserved_pdf,
    extract_layout,
    select_context_after,
    select_context_before,
)


def _png_bytes() -> bytes:
    image = Image.new("RGB", (40, 40), (38, 94, 168))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _make_source_pdf(path: Path) -> None:
    document = fitz.open()
    first = document.new_page(width=400, height=600)
    first.insert_textbox(
        fitz.Rect(40, 455, 360, 545),
        "After several hours the patrol crossed the frozen river and continued",
        fontname="Times-Roman",
        fontsize=12,
    )
    first.insert_text(fitz.Point(196, 580), "1", fontname="Times-Roman", fontsize=9)
    first.insert_link(
        {
            "kind": fitz.LINK_URI,
            "from": fitz.Rect(40, 455, 180, 475),
            "uri": "https://example.com/source",
        }
    )

    second = document.new_page(width=400, height=600)
    second.insert_textbox(
        fitz.Rect(40, 42, 360, 125),
        "toward the city before dawn, while the rest of the regiment remained behind.",
        fontname="Times-Roman",
        fontsize=12,
    )
    second.insert_image(fitz.Rect(250, 205, 350, 305), stream=_png_bytes())
    second.insert_textbox(
        fitz.Rect(40, 155, 220, 210),
        "The commander recorded the decision in his field diary.",
        fontname="Times-Roman",
        fontsize=11,
    )
    second.insert_textbox(
        fitz.Rect(235, 315, 365, 350),
        "Figure 1. The winter route.",
        fontname="Times-Italic",
        fontsize=9,
    )
    second.insert_text(fitz.Point(196, 580), "2", fontname="Times-Roman", fontsize=9)
    document.set_metadata({"title": "Synthetic fixed-layout book", "author": "Codex test"})
    document.set_toc([[1, "Opening", 1]])
    document.save(path)
    document.close()


def _make_toc_pdf(path: Path) -> None:
    document = fitz.open()
    page = document.new_page(width=400, height=600)
    page.insert_textbox(
        fitz.Rect(55, 55, 345, 85),
        "CONTENTS",
        fontname="Times-Bold",
        fontsize=15,
        align=fitz.TEXT_ALIGN_CENTER,
    )
    page.insert_textbox(
        fitz.Rect(65, 105, 350, 205),
        "1 Introduction ............................................................ 1\n"
        "1.1 First research topic .............................................. 2\n"
        "1.2 Second research topic ........................................... 3",
        fontname="Times-Roman",
        fontsize=11,
        lineheight=1.35,
    )
    page.insert_textbox(
        fitz.Rect(65, 250, 350, 315),
        "This additional paragraph gives the extractor enough source text for a realistic test.",
        fontname="Times-Roman",
        fontsize=11,
    )
    document.save(path)
    document.close()


class PreserveLayoutTests(unittest.TestCase):
    def test_toc_rows_are_reconstructed_and_left_aligned(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "toc-source.pdf"
            output = root / "toc-translated.pdf"
            _make_toc_pdf(source)

            layout = extract_layout(source)
            units = build_semantic_units(layout)
            translations = {}
            for unit in units:
                if unit.source_text == "CONTENTS":
                    translations[unit.id] = "目录"
                elif "First research topic" in unit.source_text:
                    translations[unit.id] = (
                        "1 引言 ............................................................ 1 "
                        "1.1 第一研究主题 .............................................. 2 "
                        "1.2 第二研究主题 ........................................... 3"
                    )
                else:
                    translations[unit.id] = "这是一段用于验证目录版面处理的补充译文。"

            report = compose_preserved_pdf(source, output, layout, units, translations)
            self.assertEqual(report["issue_count"], 0)
            self.assertEqual(report["toc_pages"], [1])
            self.assertEqual(report["toc_rows_rendered"], 3)

            with fitz.open(output) as translated:
                rows = []
                for block in translated[0].get_text("dict", sort=True)["blocks"]:
                    if block.get("type") != 0:
                        continue
                    for line in block.get("lines", []):
                        text = "".join(span.get("text", "") for span in line.get("spans", []))
                        if any(marker in text for marker in ("引言", "第一研究主题", "第二研究主题")):
                            rows.append((text, line["bbox"]))
                self.assertEqual(len(rows), 3)
                self.assertLess(rows[0][1][1], rows[1][1][1])
                self.assertLess(rows[1][1][1], rows[2][1][1])
                self.assertTrue(all(row[1][0] < 100 for row in rows))

    def test_cross_page_units_sliding_context_and_composition(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "source.pdf"
            output = root / "translated.pdf"
            _make_source_pdf(source)

            layout = extract_layout(source)
            units = build_semantic_units(layout)
            batches = build_translation_batches(units, max_words=100, max_chars=2000)

            cross_page = [unit for unit in units if unit.crosses_page]
            self.assertEqual(layout.page_count, 2)
            self.assertEqual(len(cross_page), 1)
            self.assertEqual(cross_page[0].pages, [1, 2])
            self.assertIn("continued toward the city", cross_page[0].source_text)
            self.assertEqual(len(batches), 1)

            translations = {
                unit.id: (
                    "巡逻队经过数小时行军后渡过冰封的河流，继续向城市前进，并在黎明前抵达，"
                    "其余部队则留在后方。"
                    if unit.crosses_page
                    else (
                        "图一：冬季路线。"
                        if unit.source_text.startswith("Figure")
                        else "指挥官在战地日记中记录了这一决定。"
                    )
                )
                for unit in units
            }
            before = select_context_before(units, min(1, len(units)), translations, 1200)
            after = select_context_after(units, min(1, len(units)), 800)
            self.assertEqual(before[0]["id"], units[0].id)
            self.assertEqual(after[0]["id"], units[1].id)

            report = compose_preserved_pdf(
                source,
                output,
                layout,
                units,
                translations,
                complex_background_policy="skip",
            )
            self.assertTrue(output.exists())
            self.assertEqual(report["issue_count"], 0)
            self.assertTrue(report["structural"]["structural_checks_passed"])
            self.assertEqual(report["translated_units"], len(units))

            with fitz.open(source) as original, fitz.open(output) as translated:
                self.assertEqual(len(original), len(translated))
                self.assertEqual(original[0].rect, translated[0].rect)
                self.assertEqual(len(original[1].get_images(full=True)), len(translated[1].get_images(full=True)))
                self.assertEqual(len(original.get_toc()), len(translated.get_toc()))
                self.assertEqual(
                    sum(len(page.get_links()) for page in original),
                    sum(len(page.get_links()) for page in translated),
                )
                self.assertEqual(original.metadata["title"], translated.metadata["title"])
                output_text = "\n".join(page.get_text() for page in translated)
                self.assertIn("巡逻队", output_text)
                self.assertNotIn("frozen river", output_text)


if __name__ == "__main__":
    unittest.main()
