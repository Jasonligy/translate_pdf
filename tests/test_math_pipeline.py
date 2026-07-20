from __future__ import annotations

import http.client
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

from math_protection import (
    MathToken,
    UnitMathProtection,
    analyze_and_protect_layout,
    classify_standalone_formula,
    find_math_ranges,
    math_tokens_are_valid,
    protect_prepared_citation_math,
    restore_math_tokens,
)
from preserve_layout import (
    CitationGroup,
    LayoutDocument,
    LayoutFrame,
    LayoutPage,
    LayoutSpan,
    SemanticUnit,
    TranslationBatch,
    fitz,
)
from translate_math_pdf import (
    _compact_pdf_copy,
    _dense_body_overlap_pages,
    _expand_body_frames_into_page_margins,
    _math_render_units_with_overlap_reflow,
    _math_rich_html,
    _standalone_formula_clip_rects,
    _translate_math_with_recovery,
)
from translate_pdf import PreparedCitation


def _span(
    text: str,
    font: str = "Times-Roman",
    x0: float = 50,
    x1: float = 150,
) -> LayoutSpan:
    return LayoutSpan(
        text=text,
        bbox=(x0, 100, x1, 112),
        origin=(x0, 110),
        font_name=font,
        font_size=11,
        color=0,
        flags=4,
    )


def _frame(
    frame_id: str,
    text: str,
    *,
    alignment: str = "left",
    spans: list[LayoutSpan] | None = None,
) -> LayoutFrame:
    return LayoutFrame(
        id=frame_id,
        page=1,
        bbox=(50, 90, 400, 125),
        text=text,
        lines=[text],
        line_bboxes=[(50, 90, 400, 125)],
        font_name=(spans or [_span(text)])[0].font_name,
        font_size=11,
        color=0,
        flags=4,
        alignment=alignment,
        rotation=0,
        role="body",
        translatable=True,
        image_overlap=0,
        spans=spans or [_span(text)],
    )


def _layout(frames: list[LayoutFrame]) -> LayoutDocument:
    return LayoutDocument(
        schema_version=4,
        input_pdf="math.pdf",
        page_count=1,
        pages=[
            LayoutPage(
                number=1,
                width=595,
                height=842,
                rotation=0,
                frames=frames,
                image_rects=[],
                link_count=0,
            )
        ],
        metadata={},
        toc_count=0,
    )


def _response(translations: dict[str, str]) -> dict[str, Any]:
    return {
        "choices": [
            {
                "message": {
                    "content": json.dumps(
                        {"translations": translations}, ensure_ascii=False
                    )
                }
            }
        ],
        "usage": {"prompt_tokens": 5, "completion_tokens": 3},
    }


class SequenceClient:
    def __init__(
        self, responses: list[dict[str, Any] | BaseException]
    ) -> None:
        self.responses = responses
        self.payloads: list[dict[str, Any]] = []

    def chat_completion(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.payloads.append(payload)
        response = self.responses[len(self.payloads) - 1]
        if isinstance(response, BaseException):
            raise response
        return response


class MathProtectionTests(unittest.TestCase):
    def test_math_rich_html_converts_unicode_scripts(self) -> None:
        self.assertEqual(
            _math_rich_html("xᵢ + yⁿ < z"),
            "x<sub>i</sub> + y<sup>n</sup> &lt; z",
        )

    def test_compact_pdf_copy_preserves_page_geometry(self) -> None:
        import pymupdf as fitz

        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "book.zh.pdf"
            with fitz.open() as document:
                page = document.new_page(width=595, height=842)
                page.insert_text((72, 72), "Compact PDF")
                document.save(source)

            compact, stats = _compact_pdf_copy(source)

            self.assertEqual(compact.name, "book.zh.compact.pdf")
            self.assertTrue(compact.exists())
            self.assertEqual(stats["method"], "font-subset-lossless")
            with fitz.open(source) as original, fitz.open(compact) as delivery:
                self.assertEqual(original.page_count, delivery.page_count)
                self.assertEqual(original[0].rect, delivery[0].rect)

    def test_detects_latex_unicode_and_theorem_numbering(self) -> None:
        source = (
            r"Definition 2.1. Let $f(x)=x^2$ and x ∈ A. "
            r"Then \frac{f(x)}{x} ≥ 0. ∎"
        )
        protected = [
            (source[item.start : item.end], item.kind)
            for item in find_math_ranges(source)
        ]
        self.assertIn(("2.1", "environment-number"), protected)
        self.assertIn(("$f(x)=x^2$", "latex-math"), protected)
        self.assertIn(("x ∈ A", "math-expression"), protected)
        self.assertTrue(any(kind == "latex-command" for _, kind in protected))
        self.assertIn(("∎", "proof-end"), protected)
        self.assertEqual(find_math_ranges("www.cambridge.org/mathematics"), [])

    def test_preserves_display_formula_but_translates_proposition(self) -> None:
        formula = _frame(
            "p0001-b001",
            "x = y + z (2.1)",
            alignment="center",
            spans=[_span("x = y + z (2.1)", "STIXTwoMath")],
        )
        proposition = _frame(
            "p0001-b002",
            "Proposition 2.2. If x = y, then the sets are equal.",
        )
        result = analyze_and_protect_layout(_layout([formula, proposition]))
        frame_map = result.layout.frame_map()
        self.assertFalse(frame_map[formula.id].translatable)
        self.assertEqual(frame_map[formula.id].role, "formula")
        self.assertTrue(frame_map[proposition.id].translatable)
        self.assertEqual(len(result.standalone_formulas), 1)
        self.assertEqual(result.theorem_environments[0].label, "proposition")
        self.assertEqual(result.theorem_environments[0].number, "2.2")

    def test_short_prose_with_equals_is_not_a_display_formula(self) -> None:
        prose = _frame(
            "p0001-b001",
            "Let x = 1 be fixed.",
            spans=[_span("Let x = 1 be fixed.", "Times-Roman")],
        )
        is_formula, _reasons, _score = classify_standalone_formula(prose)
        self.assertFalse(is_formula)

    def test_preserves_compact_fragment_adjacent_to_display_formula(self) -> None:
        formula = _frame(
            "p0001-b001",
            "λixi = 0",
            alignment="center",
            spans=[_span("λixi = 0", "STIXTwoMath", 100, 220)],
        )
        fragment = _frame(
            "p0001-b002",
            "k !",
            spans=[
                _span("k", "Times-Italic", 82, 89),
                _span(" !", "txex", 89, 102),
            ],
        )
        fragment.bbox = (82, 90, 102, 125)
        result = analyze_and_protect_layout(_layout([formula, fragment]))
        frame_map = result.layout.frame_map()
        self.assertFalse(frame_map[formula.id].translatable)
        self.assertFalse(frame_map[fragment.id].translatable)
        self.assertEqual(frame_map[fragment.id].role, "formula")
        self.assertEqual(len(result.standalone_formulas), 2)

    def test_promotes_multiline_extension_display_after_unit_ids_are_stable(
        self,
    ) -> None:
        spans = [
            _span("1{P(x)} := ", "Times-Roman", 225, 276),
            _span("{", "txex", 276, 283),
            _span("1 if P(x) is true,", "Times-Roman", 288, 372),
            _span("0 if P(x) is false.", "Times-Roman", 288, 376),
        ]
        spans[0].origin = (225, 717)
        spans[1].origin = (276, 701)
        spans[2].origin = (288, 709)
        spans[3].origin = (288, 724)
        frame = _frame(
            "p0001-b001",
            "1{P(x)} := {1 if P(x) is true,0 if P(x) is false.",
            alignment="center",
            spans=spans,
        )
        frame.bbox = (225, 690, 376, 735)

        result = analyze_and_protect_layout(_layout([frame]))
        promoted = result.layout.frame_map()[frame.id]

        self.assertEqual([unit.id for unit in result.units], ["u00001"])
        self.assertFalse(promoted.translatable)
        self.assertEqual(promoted.role, "formula")
        self.assertEqual(len(result.standalone_formulas), 1)
        self.assertEqual(
            result.standalone_formulas[0].reasons,
            ("structural-extension-display",),
        )

    def test_promotes_connector_fragment_after_unit_ids_are_stable(self) -> None:
        formula = _frame(
            "p0001-b001",
            "x =",
            spans=[_span("x =", "STIXTwoMath", 100, 130)],
        )
        formula.bbox = (100, 90, 130, 125)
        connector = _frame(
            "p0001-b002",
            "λᵢxᵢ with",
            alignment="center",
            spans=[
                _span("λ", "rtxmi", 150, 157),
                _span("ᵢ", "Times-Italic", 157, 160),
                _span("x", "Times-Italic", 162, 169),
                _span("ᵢ", "Times-Italic", 169, 172),
                _span("with", "Times-Roman", 184, 207),
            ],
        )
        connector.bbox = (150, 90, 207, 125)

        result = analyze_and_protect_layout(_layout([formula, connector]))
        promoted = result.layout.frame_map()[connector.id]

        self.assertEqual([unit.id for unit in result.units], ["u00001"])
        self.assertFalse(promoted.translatable)
        self.assertEqual(promoted.role, "formula")
        self.assertEqual(
            result.standalone_formulas[-1].reasons,
            ("connector-display-fragment",),
        )

    def test_promotes_compact_script_fragment_after_unit_ids_are_stable(
        self,
    ) -> None:
        formula = _frame(
            "p0001-b001",
            "(−αᵢ/α)",
            alignment="center",
            spans=[_span("(−αᵢ/α)", "STIXTwoMath", 300, 360)],
        )
        formula.bbox = (300, 90, 360, 125)
        base = _span("x", "Times-Italic", 363, 370)
        base.origin = (363, 110)
        script = _span("i", "Times-Italic", 370, 373)
        script.font_size = 8
        script.origin = (370, 112)
        fragment = _frame(
            "p0001-b002",
            "xi",
            spans=[base, script],
        )
        fragment.bbox = (363, 90, 373, 125)

        result = analyze_and_protect_layout(_layout([formula, fragment]))
        promoted = result.layout.frame_map()[fragment.id]

        self.assertEqual([unit.id for unit in result.units], ["u00001"])
        self.assertFalse(promoted.translatable)
        self.assertEqual(promoted.role, "formula")
        self.assertEqual(
            result.standalone_formulas[-1].reasons,
            ("compact-script-display-fragment",),
        )
        self.assertEqual(
            result.standalone_formulas[-1].source_text,
            "xᵢ",
        )

    def test_preserves_nontext_tex_delimiter_next_to_formula(self) -> None:
        formula = _frame(
            "p0001-b001",
            "x = y",
            spans=[_span("x = y", "STIXTwoMath", 100, 180)],
        )
        delimiter = _frame(
            "p0001-b002",
            "",
            spans=[_span("", "txex", 181, 188)],
        )
        delimiter.translatable = False
        delimiter.bbox = (181, 90, 188, 125)

        result = analyze_and_protect_layout(_layout([formula, delimiter]))
        preserved = result.layout.frame_map()[delimiter.id]

        self.assertEqual(preserved.role, "formula")
        self.assertEqual(len(result.standalone_formulas), 2)

    def test_formula_overlay_splits_disconnected_rows(self) -> None:
        spans = [
            _span("i", "Times-Italic", 431, 433),
            _span("=", "rtxr", 433, 438),
            _span("1", "Times-Roman", 438, 442),
            _span("u", "Times-Italic", 445, 451),
            _span("i", "Times-Italic", 451, 453),
            _span(". Then", "Times-Roman", 453, 483),
            _span("K", "Times-Italic", 99, 107),
            _span("≈", "txsy", 111, 118),
            _span("H", "Times-Italic", 121, 130),
            _span("∼", "txsy", 130, 135),
        ]
        for span in spans[:6]:
            span.bbox = (span.bbox[0], 441, span.bbox[2], 456)
            span.origin = (span.origin[0], 452)
        for span in spans[6:]:
            span.bbox = (span.bbox[0], 456, span.bbox[2], 477)
            span.origin = (span.origin[0], 466)
        frame = _frame(
            "p0001-b001",
            "i=1 ui. Then K ≈H∼",
            alignment="center",
            spans=spans,
        )
        frame.role = "formula"
        frame.translatable = False
        frame.bbox = (99, 441, 483, 477)

        rects = _standalone_formula_clip_rects(
            frame, [frame], fitz.Rect(0, 0, 612, 792)
        )

        self.assertEqual(len(rects), 2)
        self.assertTrue(all(rect.width < 70 for rect in rects))
        self.assertFalse(any(rect.x0 < 150 and rect.x1 > 400 for rect in rects))

    def test_body_margin_expansion_widens_body_frames_only(self) -> None:
        body = _frame("p0001-b001", "A body paragraph.")
        body.bbox = (100, 120, 400, 150)
        body.line_bboxes = [body.bbox]
        header = _frame("p0001-b002", "2.1 Header")
        header.bbox = (250, 60, 340, 74)
        header.line_bboxes = [header.bbox]
        formula = _frame(
            "p0001-b003",
            "x = y",
            spans=[_span("x = y", "STIXTwoMath", 220, 260)],
        )
        formula.role = "formula"
        formula.translatable = False
        layout = _layout([body, header, formula])

        stats = _expand_body_frames_into_page_margins(layout, 30, 54)

        self.assertEqual(stats["expanded_frames"], 1)
        self.assertEqual(body.bbox, (70, 120, 430, 150))
        self.assertEqual(body.line_bboxes, [(70, 120, 430, 150)])
        self.assertEqual(header.bbox, (250, 60, 340, 74))
        self.assertEqual(formula.bbox, (50, 90, 400, 125))

    def test_dense_body_overlap_pages_detects_repeated_overlaps(self) -> None:
        frames = []
        for index in range(11):
            frame = _frame(f"p0001-b{index:03d}", f"body {index}")
            y0 = 120 + index * 12
            frame.bbox = (100, y0, 430, y0 + 20)
            frame.line_bboxes = [frame.bbox]
            frames.append(frame)
        layout = _layout(frames)

        self.assertEqual(_dense_body_overlap_pages(layout), {1})

    def test_dense_body_overlap_pages_skips_formula_heavy_pages(self) -> None:
        frames = []
        for index in range(11):
            frame = _frame(f"p0001-b{index:03d}", f"body {index}")
            y0 = 120 + index * 12
            frame.bbox = (100, y0, 430, y0 + 20)
            frame.line_bboxes = [frame.bbox]
            frames.append(frame)
        for index in range(13):
            frame = _frame(f"p0001-f{index:03d}", f"x_{index} = y")
            frame.role = "formula"
            frame.translatable = False
            frame.bbox = (180, 180 + index * 18, 360, 190 + index * 18)
            frame.line_bboxes = [frame.bbox]
            frames.append(frame)
        layout = _layout(frames)

        self.assertEqual(_dense_body_overlap_pages(layout), set())

    def test_dense_overlap_reflow_merges_overlapping_pairs(self) -> None:
        first = _frame("p0001-b001", "First substantial text")
        first.bbox = (100, 120, 430, 150)
        first.line_bboxes = [first.bbox]
        second = _frame("p0001-b002", "Second substantial text")
        second.bbox = (100, 142, 430, 172)
        second.line_bboxes = [second.bbox]
        layout = _layout([first, second])
        units = [
            SemanticUnit(
                id="u00001",
                frame_ids=[first.id],
                pages=[1],
                source_text="First substantial text",
                source_sha256="source-1",
                word_count=3,
                char_count=22,
                crosses_page=False,
            ),
            SemanticUnit(
                id="u00002",
                frame_ids=[second.id],
                pages=[1],
                source_text="Second substantial text",
                source_sha256="source-2",
                word_count=3,
                char_count=23,
                crosses_page=False,
            ),
        ]

        with mock.patch(
            "translate_math_pdf._dense_body_overlap_pages", return_value={1}
        ):
            render_units, render_translations, stats = (
                _math_render_units_with_overlap_reflow(
                    layout,
                    units,
                    {"u00001": "第一", "u00002": "第二"},
                    dense_overlap_reflow=True,
                )
            )

        self.assertEqual(stats["merged_overlap_clusters"], 1)
        self.assertEqual(stats["merged_overlap_units"], 2)
        self.assertEqual([unit.id for unit in render_units], ["mathflow_u00001_u00002"])
        self.assertEqual(render_translations["mathflow_u00001_u00002"], "第一\n\n第二")

    def test_dense_overlap_reflow_skips_tiny_overlapping_pairs(self) -> None:
        first = _frame("p0001-b001", "Longer line")
        first.bbox = (100, 120, 430, 150)
        first.line_bboxes = [first.bbox]
        second = _frame("p0001-b002", "(o).")
        second.bbox = (170, 122, 190, 138)
        second.line_bboxes = [second.bbox]
        layout = _layout([first, second])
        units = [
            SemanticUnit(
                id="u00001",
                frame_ids=[first.id],
                pages=[1],
                source_text="Longer line",
                source_sha256="source-1",
                word_count=2,
                char_count=18,
                crosses_page=False,
            ),
            SemanticUnit(
                id="u00002",
                frame_ids=[second.id],
                pages=[1],
                source_text="(o).",
                source_sha256="source-2",
                word_count=1,
                char_count=4,
                crosses_page=False,
            ),
        ]

        with mock.patch(
            "translate_math_pdf._dense_body_overlap_pages", return_value={1}
        ):
            render_units, _render_translations, stats = (
                _math_render_units_with_overlap_reflow(
                    layout,
                    units,
                    {"u00001": "较长一行", "u00002": "(o)。"},
                    dense_overlap_reflow=True,
                )
            )

        self.assertEqual(stats["merged_overlap_clusters"], 0)
        self.assertEqual([unit.id for unit in render_units], ["u00001", "u00002"])

    def test_different_text_line_baselines_are_not_superscripts(self) -> None:
        spans = [
            _span("103", "Times-Roman", 50, 68),
            _span(" Author ", "Times-Roman", 68, 120),
            _span("104", "Times-Roman", 50, 68),
            _span(" Writer", "Times-Roman", 68, 120),
        ]
        spans[2].origin = (50, 130)
        spans[3].origin = (68, 130)
        frame = _frame(
            "p0001-b001",
            "103 Author 104 Writer",
            spans=spans,
        )
        result = analyze_and_protect_layout(_layout([frame]))
        self.assertEqual(result.token_count, 0)

    def test_math_font_span_and_environment_number_are_tokenized(self) -> None:
        spans = [
            _span("Definition 3.4. Let ", "Times-Bold", 50, 170),
            _span("x", "Times-Italic", 170, 178),
            _span(" be positive.", "Times-Roman", 178, 250),
        ]
        frame = _frame(
            "p0001-b001",
            "Definition 3.4. Let x be positive.",
            spans=spans,
        )
        result = analyze_and_protect_layout(_layout([frame]))
        protection = result.unit_protections["u00001"]
        values = {item.source: item.kind for item in protection.tokens}
        self.assertEqual(values["3.4"], "environment-number")
        self.assertEqual(values["x"], "math-font-span")
        self.assertNotIn("Definition", values)

    def test_adjacent_math_font_spans_are_grouped(self) -> None:
        spans = [
            _span("Let ", "Times-Roman", 50, 75),
            _span("f", "Times-Italic", 75, 82),
            _span("(", "Times-Roman", 82, 86),
            _span("x", "Times-Italic", 86, 93),
            _span(")", "Times-Roman", 93, 97),
            _span(" be continuous.", "Times-Roman", 97, 180),
        ]
        frame = _frame(
            "p0001-b001",
            "Let f(x) be continuous.",
            spans=spans,
        )
        result = analyze_and_protect_layout(_layout([frame]))
        tokens = result.unit_protections["u00001"].tokens
        self.assertEqual(len(tokens), 1)
        self.assertEqual(tokens[0].source, "f(x)")

    def test_repairs_tx_font_unicode_and_superscript_geometry(self) -> None:
        spans = [
            _span("Work in ", "Times-Roman", 50, 95),
            _span("R", "txsyb", 95, 103),
            _span("n", "Times-Italic", 103, 108),
            _span(" with ", "Times-Roman", 108, 138),
            _span("≡", "txsy", 138, 143),
            _span("x", "Times-Italic", 143, 150),
            _span(", ", "rtxmi", 150, 157),
            _span("u", "Times-Italic", 157, 164),
            _span("⊗", "txsy", 164, 169),
            _span(" and ", "Times-Roman", 169, 195),
            _span("!", "txmia", 195, 201),
            _span(" ", "Times-Roman", 201, 204),
            _span("!", "txsyc", 204, 211),
            _span(" o.", "Times-Roman", 211, 226),
        ]
        spans[2].font_size = 7.8
        spans[2].origin = (103, 106)
        frame = _frame(
            "p0001-b001",
            "Work in Rn with ≡x, u⊗ and ! ! o.",
            spans=spans,
        )
        result = analyze_and_protect_layout(_layout([frame]))
        protection = result.unit_protections["u00001"]
        self.assertEqual(
            protection.original_source,
            "Work in ℝⁿ with ⟨x, u⟩ and v ≠ o.",
        )
        self.assertGreaterEqual(result.font_normalization_count, 5)
        formulas = "".join(token.source for token in protection.tokens)
        self.assertIn("ℝⁿ", formulas)
        self.assertIn("⟨x, u⟩", formulas)
        self.assertIn("v", formulas)
        self.assertIn("≠", formulas)

    def test_repairs_script_minus_and_large_set_braces(self) -> None:
        spans = [
            _span("Let ", "Times-Roman", 50, 70),
            _span("K", "txsy", 70, 78),
            _span(" contain ", "Times-Roman", 78, 120),
            _span('"', "txex", 120, 125),
            _span("x", "Times-Italic", 125, 132),
            _span(" ↔", "txsy", 132, 143),
            _span("y", "Times-Italic", 143, 150),
            _span("#", "txex", 150, 155),
            _span(".", "Times-Roman", 155, 158),
        ]
        frame = _frame(
            "p0001-b001",
            'Let K contain "x ↔y#.',
            spans=spans,
        )
        result = analyze_and_protect_layout(_layout([frame]))
        source = result.unit_protections["u00001"].original_source
        self.assertEqual(source, "Let 𝒦 contain {x −y}.")

    def test_token_validation_requires_exact_order_and_restores(self) -> None:
        protection = UnitMathProtection(
            unit_id="u00001",
            pages=(1,),
            original_source="Let x = 1 and y = 2.",
            protected_source="Let ⟦M000001⟧ and ⟦M000002⟧.",
            tokens=(
                MathToken("⟦M000001⟧", "x = 1", "math-expression"),
                MathToken("⟦M000002⟧", "y = 2", "math-expression"),
            ),
        )
        valid = "令 ⟦M000001⟧，并且 ⟦M000002⟧。"
        self.assertTrue(math_tokens_are_valid(valid, protection)[0])
        self.assertEqual(
            restore_math_tokens(valid, protection),
            "令 x = 1，并且 y = 2。",
        )
        reversed_tokens = "令 ⟦M000002⟧，并且 ⟦M000001⟧。"
        self.assertTrue(math_tokens_are_valid(reversed_tokens, protection)[0])
        duplicated = "令 ⟦M000001⟧，并且 ⟦M000001⟧。"
        self.assertFalse(math_tokens_are_valid(duplicated, protection)[0])

    def test_citation_math_is_added_to_existing_protected_tokens(self) -> None:
        group = CitationGroup(
            id="c0001-footnote",
            role="footnote",
            page=1,
            frame_ids=["p0001-b001"],
            member_unit_ids=["u00001"],
            source_text="See Author (2020), where x = y + 1.",
            source_sha256="source",
            word_count=8,
            char_count=38,
        )
        prepared = PreparedCitation(
            group=group,
            protected_source="See ⟦P0000⟧, where x = y + 1.",
            protected_tokens={"⟦P0000⟧": "Author (2020)"},
            parse_fallbacks=0,
        )
        protected, count = protect_prepared_citation_math(prepared)
        self.assertEqual(count, 1)
        self.assertIn("⟦P0001⟧", protected.protected_source)
        self.assertEqual(protected.protected_tokens["⟦P0001⟧"], "x = y + 1")

    def test_api_recovery_retries_a_changed_math_token(self) -> None:
        unit = SemanticUnit(
            id="u00001",
            frame_ids=["p0001-b001"],
            pages=[1],
            source_text="Let ⟦M000001⟧.",
            source_sha256="source",
            word_count=2,
            char_count=16,
            crosses_page=False,
        )
        protection = UnitMathProtection(
            unit_id=unit.id,
            pages=(1,),
            original_source="Let x = 1.",
            protected_source=unit.source_text,
            tokens=(
                MathToken("⟦M000001⟧", "x = 1", "math-expression"),
            ),
        )
        batch = TranslationBatch(
            index=1,
            unit_ids=[unit.id],
            word_count=2,
            char_count=16,
        )
        client = SequenceClient(
            [
                _response({unit.id: "令 x = 1。"}),
                _response({unit.id: "令 ⟦M000001⟧。"}),
            ]
        )
        args = SimpleNamespace(
            model="deepseek-v4-flash",
            thinking=False,
            temperature=0.1,
            response_retries=2,
            prompt=None,
        )
        cached: dict[str, str] = {}
        translated, _usage, _cost, requests = _translate_math_with_recovery(
            client,
            batch,
            [unit.id],
            {unit.id: unit},
            {unit.id: protection},
            [],
            [],
            "",
            {},
            args,
            cached.update,
        )
        self.assertEqual(requests, 2)
        self.assertEqual(translated[unit.id], "令 ⟦M000001⟧。")
        self.assertEqual(cached, translated)

    @mock.patch("translate_math_pdf.time.sleep")
    def test_api_recovery_retries_an_incomplete_http_response(
        self, sleep: mock.Mock
    ) -> None:
        unit = SemanticUnit(
            id="u00001",
            frame_ids=["p0001-b001"],
            pages=[1],
            source_text="Let ⟦M000001⟧.",
            source_sha256="source",
            word_count=2,
            char_count=16,
            crosses_page=False,
        )
        protection = UnitMathProtection(
            unit_id=unit.id,
            pages=(1,),
            original_source="Let x = 1.",
            protected_source=unit.source_text,
            tokens=(
                MathToken("⟦M000001⟧", "x = 1", "math-expression"),
            ),
        )
        batch = TranslationBatch(
            index=25,
            unit_ids=[unit.id],
            word_count=2,
            char_count=16,
        )
        client = SequenceClient(
            [
                http.client.IncompleteRead(b'{"choices":['),
                _response({unit.id: "令 ⟦M000001⟧。"}),
            ]
        )
        args = SimpleNamespace(
            model="deepseek-v4-flash",
            thinking=False,
            temperature=0.1,
            response_retries=4,
            prompt=None,
        )
        cached: dict[str, str] = {}

        translated, _usage, _cost, requests = _translate_math_with_recovery(
            client,
            batch,
            [unit.id],
            {unit.id: unit},
            {unit.id: protection},
            [],
            [],
            "",
            {},
            args,
            cached.update,
        )

        self.assertEqual(requests, 2)
        self.assertEqual(translated[unit.id], "令 ⟦M000001⟧。")
        self.assertEqual(cached, translated)
        sleep.assert_called_once_with(1)


if __name__ == "__main__":
    unittest.main()
