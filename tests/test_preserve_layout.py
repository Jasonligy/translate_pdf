from __future__ import annotations

import io
import tempfile
import unittest
from pathlib import Path

import pymupdf as fitz
from PIL import Image

from preserve_layout import (
    build_citation_groups,
    build_semantic_units,
    build_translation_batches,
    compose_preserved_pdf,
    citation_markers,
    extract_layout,
    pre_subset_layout_font,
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


def _make_citation_pdf(path: Path) -> None:
    document = fitz.open()
    page = document.new_page(width=400, height=600)
    page.insert_textbox(
        fitz.Rect(45, 70, 355, 235),
        "This paragraph provides enough normal-sized text to establish the body font. "
        "It continues over several lines so the smaller note font can be detected. "
        "The citation marker belongs to the final sentence shown below.",
        fontname="Times-Roman",
        fontsize=11,
        lineheight=1.25,
    )
    marker_text = "Research confirms the result."
    origin = fitz.Point(45, 265)
    page.insert_text(origin, marker_text, fontname="Times-Roman", fontsize=11)
    marker_x = origin.x + fitz.get_text_length(marker_text, fontname="Times-Roman", fontsize=11)
    page.insert_text(
        fitz.Point(marker_x + 1, origin.y - 3.5),
        "12",
        fontname="Times-Roman",
        fontsize=6.4,
    )
    page.draw_line(fitz.Point(45, 475), fitz.Point(120, 475), color=(0, 0, 0), width=0.6)
    page.insert_textbox(
        fitz.Rect(45, 485, 355, 545),
        "12 Smith, John, The Example Book (London, 2001).",
        fontname="Times-Roman",
        fontsize=8.5,
        lineheight=1.1,
    )

    reference = document.new_page(width=400, height=600)
    reference.insert_textbox(
        fitz.Rect(55, 55, 345, 85),
        "SELECTED BIBLIOGRAPHY",
        fontname="Times-Bold",
        fontsize=15,
        align=fitz.TEXT_ALIGN_CENTER,
    )
    reference.insert_textbox(
        fitz.Rect(55, 115, 350, 155),
        "- Upton, Anthony F., Finland in Crisis 1940-1941 (London, 1964).",
        fontname="Times-Roman",
        fontsize=9,
    )
    reference.insert_textbox(
        fitz.Rect(70, 155, 350, 195),
        "- Smith, John, Another Study (Oxford, 2008).",
        fontname="Times-Roman",
        fontsize=9,
    )

    continued = document.new_page(width=400, height=600)
    continued.insert_text(
        fitz.Point(55, 70), "3", fontname="Times-Roman", fontsize=10
    )
    continued.insert_text(
        fitz.Point(143, 70),
        "SELECTED BIBLIOGRAPHY",
        fontname="Times-Roman",
        fontsize=10,
    )
    continued.insert_textbox(
        fitz.Rect(55, 115, 350, 165),
        "- Jones, Alice, A Continued Reference (Paris, 2012).",
        fontname="Times-Roman",
        fontsize=9,
    )

    index_page = document.new_page(width=400, height=600)
    index_page.insert_text(
        fitz.Point(55, 70), "4", fontname="Times-Roman", fontsize=10
    )
    index_page.insert_text(
        fitz.Point(185, 70), "INDEX", fontname="Times-Roman", fontsize=10
    )
    index_page.insert_textbox(
        fitz.Rect(55, 115, 185, 180),
        "Alpha entry 1, 2, 3.",
        fontname="Times-Roman",
        fontsize=9,
    )
    index_page.insert_textbox(
        fitz.Rect(215, 215, 345, 280),
        "Beta entry 4, 5, 6.",
        fontname="Times-Roman",
        fontsize=9,
    )
    document.save(path)
    document.close()


def _make_running_header_pdf(path: Path) -> None:
    document = fitz.open()
    first = document.new_page(width=400, height=600)
    first.insert_textbox(
        fitz.Rect(45, 455, 355, 545),
        "After a long discussion the unfinished sentence continues",
        fontname="Times-Roman",
        fontsize=11,
    )

    second = document.new_page(width=400, height=600)
    second.insert_text(
        fitz.Point(45, 70), "2", fontname="Times-Roman", fontsize=10
    )
    heading = "CHAPTER TITLE"
    heading_width = fitz.get_text_length(
        heading, fontname="Times-Roman", fontsize=10
    )
    second.insert_text(
        fitz.Point((400 - heading_width) / 2, 70),
        heading,
        fontname="Times-Roman",
        fontsize=10,
    )
    second.insert_textbox(
        fitz.Rect(45, 105, 355, 190),
        "on the next page and ends here.",
        fontname="Times-Roman",
        fontsize=11,
    )
    document.save(path)
    document.close()


class PreserveLayoutTests(unittest.TestCase):
    def test_pre_subset_layout_font_preserves_required_tables(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            from fontTools.ttLib import TTFont

            render_font, stats = pre_subset_layout_font(
                None,
                Path(temp_dir),
                ["这是用于验证字体子集的中文。", "An embedded-font çheck."],
            )

            self.assertTrue(stats["enabled"], stats.get("reason"))
            self.assertTrue(render_font.exists())
            self.assertEqual(
                stats["selection"]["method"], "best-character-coverage"
            )
            self.assertLessEqual(
                stats["render_size_bytes"], stats["source_size_bytes"]
            )
            self.assertGreater(stats["requested_character_count"], 20)
            with TTFont(render_font, lazy=True) as font:
                self.assertIn("post", font)
                self.assertIn(ord("中"), font.getBestCmap())

    def test_running_header_shifted_into_next_body_unit_is_realigned(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "shifted-running-header.pdf"
            output = root / "shifted-running-header-translated.pdf"
            _make_running_header_pdf(source)

            layout = extract_layout(source)
            units = build_semantic_units(layout)
            header_frame = next(
                frame
                for frame in layout.pages[1].frames
                if "CHAPTER TITLE" in frame.text
            )
            owner = next(unit for unit in units if header_frame.id in unit.frame_ids)
            next_unit = units[units.index(owner) + 1]
            translations = {
                unit.id: "补充译文。" for unit in units
            }
            translations[owner.id] = (
                "经过长时间讨论，未完的句子继续。尽管相隔很远，他们仍通过信件保持联系，"
                "这个句子最终在下一页结束。"
            )
            translations[next_unit.id] = "章节标题 2"

            report = compose_preserved_pdf(
                source, output, layout, units, translations
            )
            self.assertEqual(report["issue_count"], 0)
            self.assertEqual(report["running_header_translation_realignments"], 1)

            with fitz.open(output) as rendered:
                self.assertIn("未完的句子继续", rendered[0].get_text())
                self.assertNotIn("最终在下一页结束", rendered[0].get_text())
                second_text = rendered[1].get_text()
                self.assertIn("章节标题", second_text)
                self.assertIn("最终在下一页结束", second_text)
                self.assertEqual(second_text.count("章节标题"), 1)

    def test_running_header_is_removed_from_cross_page_body_flow(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "running-header.pdf"
            output = root / "running-header-translated.pdf"
            _make_running_header_pdf(source)

            layout = extract_layout(source)
            units = build_semantic_units(layout)
            header_frame = next(
                frame
                for frame in layout.pages[1].frames
                if "CHAPTER TITLE" in frame.text
            )
            header_unit = next(
                unit for unit in units if header_frame.id in unit.frame_ids
            )
            self.assertTrue(header_unit.crosses_page)

            translations = {}
            for unit in units:
                if unit.id == header_unit.id:
                    translations[unit.id] = "经过长时间讨论，未完的句子继续。2 章节标题"
                elif "on the next page" in unit.source_text:
                    translations[unit.id] = "句子在下一页结束。"
                else:
                    translations[unit.id] = "章节标题"

            report = compose_preserved_pdf(
                source, output, layout, units, translations
            )
            self.assertEqual(report["issue_count"], 0)
            self.assertEqual(report["running_header_frames_detected"], 1)
            self.assertEqual(report["running_headers_recovered"], 1)
            self.assertEqual(report["running_header_suffixes_stripped"], 1)

            with fitz.open(output) as rendered:
                first_text = rendered[0].get_text()
                self.assertIn("未完的句子继续", first_text)
                self.assertNotIn("章节标题", first_text)

                lines = [
                    line
                    for block in rendered[1].get_text("dict", sort=True)["blocks"]
                    if block.get("type") == 0
                    for line in block.get("lines", [])
                ]
                heading_line = next(
                    line
                    for line in lines
                    if "章节标题"
                    in "".join(span.get("text", "") for span in line.get("spans", []))
                )
                page_number_line = next(
                    line
                    for line in lines
                    if "".join(
                        span.get("text", "") for span in line.get("spans", [])
                    ).strip()
                    == "2"
                )
                heading_center = (
                    heading_line["bbox"][0] + heading_line["bbox"][2]
                ) / 2
                self.assertAlmostEqual(
                    heading_center, rendered[1].rect.width / 2, delta=8
                )
                self.assertLess(page_number_line["bbox"][0], 100)
                self.assertTrue(
                    all(
                        6.0 <= float(span["size"]) <= 10.1
                        for line in (heading_line, page_number_line)
                        for span in line.get("spans", [])
                    )
                )

    def test_citation_roles_superscripts_grouping_and_rich_rendering(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "citations.pdf"
            output = root / "citations-translated.pdf"
            _make_citation_pdf(source)

            layout = extract_layout(source)
            units = build_semantic_units(layout)
            groups = build_citation_groups(layout, units)
            marker_frame = next(
                frame
                for page in layout.pages
                for frame in page.frames
                if "Research confirms" in frame.text
            )
            self.assertEqual(citation_markers(marker_frame), ["12"])
            self.assertTrue(
                any(frame.role == "footnote" for frame in layout.pages[0].frames)
            )
            self.assertEqual(
                sum(frame.role == "reference" for frame in layout.pages[1].frames), 2
            )
            self.assertEqual({group.role for group in groups}, {"footnote", "reference"})

            translations = {
                unit.id: (
                    "参考文献"
                    if "SELECTED BIBLIOGRAPHY" in unit.source_text
                    else (
                        "4 索引"
                        if "INDEX" in unit.source_text
                        else (
                            "左栏条目 1、2、3。"
                            if "Alpha entry" in unit.source_text
                            else (
                                "右栏条目 4、5、6。"
                                if "Beta entry" in unit.source_text
                                else "研究证实了这一结果。12"
                            )
                        )
                    )
                )
                for unit in units
            }
            group_translations = {
                group.id: (
                    "12 Smith, John，《示例著作》(London, 2001)."
                    if group.role == "footnote"
                    else (
                        "精选参考书目 3\n"
                        "- Jones, Alice，《续篇参考资料》(Paris, 2012)."
                        if group.page == 3
                        else
                        "- Upton, Anthony F.，《危机中的芬兰》(London, 1964).\n"
                        "- Smith, John，《另一项研究》(Oxford, 2008)."
                    )
                )
                for group in groups
            }
            report = compose_preserved_pdf(
                source,
                output,
                layout,
                units,
                translations,
                citation_groups=groups,
                citation_translations=group_translations,
            )
            self.assertEqual(report["issue_count"], 0)
            self.assertEqual(report["citation_groups_rendered"], 3)
            self.assertEqual(report["running_headers_recovered"], 2)
            self.assertGreaterEqual(report["smallest_rendered_font_size"], 5.0)
            self.assertTrue(report["structural"]["structural_checks_passed"])

            with fitz.open(output) as rendered:
                page_text = rendered[0].get_text()
                self.assertIn("研究证实", page_text)
                reference_lines = [
                    line
                    for block in rendered[1].get_text("dict", sort=True)["blocks"]
                    if block.get("type") == 0
                    for line in block.get("lines", [])
                ]
                heading = next(
                    line
                    for line in reference_lines
                    if "参考文献" in "".join(
                        span.get("text", "") for span in line.get("spans", [])
                    )
                )
                center = (heading["bbox"][0] + heading["bbox"][2]) / 2
                self.assertAlmostEqual(center, rendered[1].rect.width / 2, delta=8)
                continued_lines = [
                    line
                    for block in rendered[2].get_text("dict", sort=True)["blocks"]
                    if block.get("type") == 0
                    for line in block.get("lines", [])
                ]
                running_heading = next(
                    line
                    for line in continued_lines
                    if "参考文献" in "".join(
                        span.get("text", "") for span in line.get("spans", [])
                    )
                )
                page_number = next(
                    line
                    for line in continued_lines
                    if "".join(
                        span.get("text", "") for span in line.get("spans", [])
                    ).strip()
                    == "3"
                )
                heading_center = (
                    running_heading["bbox"][0] + running_heading["bbox"][2]
                ) / 2
                self.assertAlmostEqual(
                    heading_center, rendered[2].rect.width / 2, delta=8
                )
                self.assertLess(page_number["bbox"][0], 100)
                index_lines = [
                    line
                    for block in rendered[3].get_text("dict", sort=True)["blocks"]
                    if block.get("type") == 0
                    for line in block.get("lines", [])
                ]
                left_entry = next(
                    line
                    for line in index_lines
                    if "左栏条目" in "".join(
                        span.get("text", "") for span in line.get("spans", [])
                    )
                )
                right_entry = next(
                    line
                    for line in index_lines
                    if "右栏条目" in "".join(
                        span.get("text", "") for span in line.get("spans", [])
                    )
                )
                self.assertLess(left_entry["bbox"][0], 100)
                self.assertGreater(right_entry["bbox"][0], 200)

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
                page_text = translated[0].get_text()
                self.assertIn("目录", page_text)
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
