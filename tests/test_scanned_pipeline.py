from __future__ import annotations

import hashlib
import json
import unittest

from preserve_layout import LayoutDocument, LayoutFrame, LayoutPage, SemanticUnit
from scan_layout import (
    build_scan_semantic_units,
    build_scan_translation_batches,
)
from translate_scanned_pdf import parse_scan_translation_response


def _frame(
    frame_id: str,
    page: int,
    bbox: tuple[float, float, float, float],
    text: str,
    *,
    role: str = "body",
    font_size: float = 12.0,
    alignment: str = "left",
) -> LayoutFrame:
    return LayoutFrame(
        id=frame_id,
        page=page,
        bbox=bbox,
        text=text,
        lines=[text],
        line_bboxes=[bbox],
        font_name="Times-Roman",
        font_size=font_size,
        color=0,
        flags=4,
        alignment=alignment,
        rotation=0,
        role=role,
        translatable=True,
        image_overlap=1.0,
        spans=[],
    )


def _page(number: int, frames: list[LayoutFrame]) -> LayoutPage:
    return LayoutPage(
        number=number,
        width=400,
        height=600,
        rotation=0,
        frames=frames,
        image_rects=[(0, 0, 400, 600)],
        link_count=0,
    )


def _layout(pages: list[LayoutPage]) -> LayoutDocument:
    return LayoutDocument(
        schema_version=4,
        input_pdf="scan.pdf",
        page_count=len(pages),
        pages=pages,
        metadata={},
        toc_count=0,
    )


def _unit(index: int) -> SemanticUnit:
    source = f"Complete paragraph {index}."
    return SemanticUnit(
        id=f"u{index:05d}",
        frame_ids=[f"p0001-b{index:03d}"],
        pages=[1],
        source_text=source,
        source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        word_count=3,
        char_count=len(source),
        crosses_page=False,
    )


class ScannedPipelineTests(unittest.TestCase):
    def test_reconstructs_ocr_fragments_across_page_headers(self) -> None:
        first = _page(
            1,
            [
                _frame(
                    "p0001-b001",
                    1,
                    (150, 35, 250, 55),
                    "FOREWORD",
                    role="header",
                    font_size=10,
                ),
                _frame(
                    "p0001-b002",
                    1,
                    (40, 500, 360, 528),
                    "This para¬",
                    role="caption",
                ),
                _frame(
                    "p0001-b003",
                    1,
                    (40, 526, 360, 560),
                    "graph crosses",
                ),
            ],
        )
        second = _page(
            2,
            [
                _frame(
                    "p0002-b001",
                    2,
                    (150, 35, 250, 55),
                    "FOREWORD",
                    role="header",
                    font_size=10,
                ),
                _frame(
                    "p0002-b002",
                    2,
                    (40, 65, 360, 95),
                    "the page and ends.",
                ),
                _frame(
                    "p0002-b003",
                    2,
                    (40, 98, 360, 128),
                    "A new paragraph ends.",
                ),
            ],
        )

        units, stats = build_scan_semantic_units(_layout([first, second]))
        joined = next(unit for unit in units if "This paragraph" in unit.source_text)

        self.assertEqual(
            joined.source_text,
            "This paragraph crosses the page and ends.",
        )
        self.assertEqual(
            joined.frame_ids,
            ["p0001-b002", "p0001-b003", "p0002-b002"],
        )
        self.assertEqual(joined.pages, [1, 2])
        self.assertTrue(joined.crosses_page)
        self.assertEqual(stats.scanned_page_count, 2)
        self.assertEqual(stats.cross_page_unit_count, 1)
        self.assertEqual(stats.joined_frame_count, 2)
        self.assertEqual(first.frames[1].role, "body")

    def test_sentence_end_keeps_neighboring_paragraphs_separate(self) -> None:
        page = _page(
            1,
            [
                _frame(
                    "p0001-b001",
                    1,
                    (40, 100, 360, 130),
                    "The first paragraph ends.",
                ),
                _frame(
                    "p0001-b002",
                    1,
                    (40, 131, 360, 161),
                    "The second paragraph also ends.",
                ),
            ],
        )
        units, _stats = build_scan_semantic_units(_layout([page]))
        self.assertEqual(len(units), 2)
        self.assertEqual(units[0].source_text, "The first paragraph ends.")
        self.assertEqual(units[1].source_text, "The second paragraph also ends.")

    def test_centered_multiline_subtitle_is_one_unit(self) -> None:
        page = _page(
            1,
            [
                _frame(
                    "p0001-b001",
                    1,
                    (45, 100, 355, 130),
                    "A turning-point—My first",
                    role="caption",
                    alignment="center",
                ),
                _frame(
                    "p0001-b002",
                    1,
                    (48, 129, 352, 159),
                    "regimental service—Coronation",
                    role="caption",
                    alignment="center",
                ),
                _frame(
                    "p0001-b003",
                    1,
                    (95, 158, 305, 188),
                    "in Moscow—New commands",
                    role="caption",
                    alignment="center",
                ),
                _frame(
                    "p0001-b004",
                    1,
                    (45, 205, 355, 260),
                    "IN this chapter the narrative begins.",
                    alignment="center",
                ),
            ],
        )
        units, _stats = build_scan_semantic_units(_layout([page]))
        self.assertEqual(len(units), 2)
        self.assertEqual(
            units[0].source_text,
            (
                "A turning-point—My first regimental service—Coronation "
                "in Moscow—New commands"
            ),
        )
        self.assertEqual(
            units[1].source_text,
            "IN this chapter the narrative begins.",
        )

    def test_scan_batches_have_a_hard_unit_limit(self) -> None:
        batches = build_scan_translation_batches(
            [_unit(index) for index in range(1, 8)],
            max_words=1000,
            max_chars=10000,
            max_units=3,
        )
        self.assertEqual([len(batch.unit_ids) for batch in batches], [3, 3, 1])

    def test_boundary_protocol_accepts_aligned_translation(self) -> None:
        content = json.dumps(
            {
                "translations": [
                    {
                        "id": "u00001",
                        "text": "⟦SCAN:u00001:BEGIN⟧正确译文。⟦SCAN:u00001:END⟧",
                    }
                ]
            },
            ensure_ascii=False,
        )
        valid, invalid = parse_scan_translation_response(content, ["u00001"])
        self.assertEqual(valid, {"u00001": "正确译文。"})
        self.assertEqual(invalid, {})

    def test_boundary_protocol_rejects_cross_unit_resegmentation(self) -> None:
        content = json.dumps(
            {
                "translations": [
                    {
                        "id": "u00001",
                        "text": (
                            "⟦SCAN:u00001:BEGIN⟧第一段"
                            "⟦SCAN:u00002:BEGIN⟧第二段"
                            "⟦SCAN:u00002:END⟧"
                            "⟦SCAN:u00001:END⟧"
                        ),
                    },
                    {
                        "id": "u00002",
                        "text": "⟦SCAN:u00002:BEGIN⟧第二段⟦SCAN:u00002:END⟧",
                    },
                ]
            },
            ensure_ascii=False,
        )
        valid, invalid = parse_scan_translation_response(
            content, ["u00001", "u00002"]
        )
        self.assertEqual(valid, {"u00002": "第二段"})
        self.assertIn("u00001", invalid)


if __name__ == "__main__":
    unittest.main()
