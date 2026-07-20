#!/usr/bin/env python3
"""Re-render a normal fixed-layout translation with math-aware formula preservation.

This recovery command never calls a translation API. It maps the completed
normal-pipeline translation cache to math-aware semantic units, preserves
standalone formula frames from the source PDF, and writes explicit reuse and
math QA reports.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import preserve_layout as layout_base
import translate_math_pdf as math_base
import translate_pdf as base
from math_protection import (
    MATH_PROTECTION_VERSION,
    FormulaFrame,
    analyze_and_protect_layout,
    normalized_math_frame,
    normalize_trace_math_layout,
    validate_math_output,
)


def _load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError) as exc:
        raise base.PipelineError(f"Cannot read required JSON file {path}: {exc}") from exc


def _load_normal_units(normal_out: Path) -> list[layout_base.SemanticUnit]:
    payload = _load_json(normal_out / "layout" / "units.json")
    if not isinstance(payload, list):
        raise base.PipelineError("Normal layout/units.json must contain a list.")
    return [layout_base.SemanticUnit.from_dict(item) for item in payload]


def _sanitize_translation_text(text: str) -> str:
    """Convert known PDF accent controls and remove other unsafe controls."""

    # In this publisher's extracted text, two U+0005 characters encode a
    # diaeresis/double-dot accent used for second derivatives such as y-dot-dot.
    text = re.sub(
        r"\x05\x05([A-Za-z\u0370-\u03ff])",
        lambda match: match.group(1) + "\u0308",
        text,
    )
    text = re.sub(
        r"([A-Za-z\u0370-\u03ff])\x05\x05",
        lambda match: match.group(1) + "\u0308",
        text,
    )
    return "".join(
        char
        for char in text
        if char in "\t\n\r" or ord(char) >= 32
    )


def _load_normal_translation(normal_out: Path, unit_id: str) -> str:
    payload = _load_json(normal_out / "layout" / "translations" / f"{unit_id}.json")
    translation = _sanitize_translation_text(
        str(payload.get("translation") or "")
    ).strip()
    if not translation:
        raise base.PipelineError(
            f"Normal translation cache is empty for unit {unit_id}."
        )
    return translation


def reuse_normal_translations(
    math_units: list[layout_base.SemanticUnit],
    normal_units: list[layout_base.SemanticUnit],
    normal_out: Path,
    protections: dict[str, Any],
) -> tuple[dict[str, str], dict[str, Any]]:
    """Map normal cached Chinese onto math units using stable frame IDs."""

    normal_by_frames = {
        tuple(unit.frame_ids): unit
        for unit in normal_units
    }
    normal_for_frame = {
        frame_id: unit
        for unit in normal_units
        for frame_id in unit.frame_ids
    }
    cache: dict[str, str] = {}

    def translation_for(unit: layout_base.SemanticUnit) -> str:
        if unit.id not in cache:
            cache[unit.id] = _load_normal_translation(normal_out, unit.id)
        return cache[unit.id]

    translations: dict[str, str] = {}
    exact_units = 0
    composite_units = 0
    composite_details: list[dict[str, Any]] = []
    token_units = 0
    literal_safe_units = 0
    literal_mismatch_units = 0
    tokens_total = 0
    tokens_found_literal = 0
    mismatch_examples: list[dict[str, Any]] = []

    for math_unit in math_units:
        normal_unit = normal_by_frames.get(tuple(math_unit.frame_ids))
        if normal_unit is not None:
            translations[math_unit.id] = translation_for(normal_unit)
            exact_units += 1
            normal_ids = [normal_unit.id]
        else:
            owners: list[layout_base.SemanticUnit] = []
            seen: set[str] = set()
            for frame_id in math_unit.frame_ids:
                owner = normal_for_frame.get(frame_id)
                if owner is not None and owner.id not in seen:
                    owners.append(owner)
                    seen.add(owner.id)
            if not owners:
                raise base.PipelineError(
                    f"Cannot map math unit {math_unit.id} to any normal cache unit."
                )
            translations[math_unit.id] = "\n\n".join(
                translation_for(owner) for owner in owners
            )
            composite_units += 1
            normal_ids = [owner.id for owner in owners]
            composite_details.append(
                {
                    "math_unit_id": math_unit.id,
                    "pages": math_unit.pages,
                    "normal_unit_ids": normal_ids,
                    "frame_ids": math_unit.frame_ids,
                }
            )

        protection = protections[math_unit.id]
        if not protection.tokens:
            continue
        token_units += 1
        translation = translations[math_unit.id]
        missing: list[dict[str, str]] = []
        for token in protection.tokens:
            tokens_total += 1
            if token.source in translation:
                tokens_found_literal += 1
            else:
                missing.append({"source": token.source, "kind": token.kind})
        if missing:
            literal_mismatch_units += 1
            if len(mismatch_examples) < 100:
                mismatch_examples.append(
                    {
                        "math_unit_id": math_unit.id,
                        "normal_unit_ids": normal_ids,
                        "pages": math_unit.pages,
                        "missing_tokens": missing,
                    }
                )
        else:
            literal_safe_units += 1

    if len(translations) != len(math_units):
        raise base.PipelineError(
            f"Mapped {len(translations)} of {len(math_units)} math units."
        )

    stats = {
        "mode": "local-normal-cache-reuse",
        "api_calls": 0,
        "math_unit_count": len(math_units),
        "normal_unit_count": len(normal_units),
        "exact_frame_unit_matches": exact_units,
        "composite_cross_page_units": composite_units,
        "composite_details": composite_details,
        "protected_inline_unit_count": token_units,
        "literal_safe_inline_units": literal_safe_units,
        "literal_mismatch_inline_units": literal_mismatch_units,
        "inline_tokens_total": tokens_total,
        "inline_tokens_found_literal": tokens_found_literal,
        "inline_tokens_not_found_literal": tokens_total - tokens_found_literal,
        "literal_token_retention_rate": round(
            tokens_found_literal / max(1, tokens_total), 6
        ),
        "mismatch_examples": mismatch_examples,
        "warning": (
            "Standalone formulas are restored from the source PDF. Inline formulas "
            "come from the earlier normal translation and are not guaranteed to be "
            "character-for-character identical when listed as mismatches."
        ),
    }
    return translations, stats


def promote_reuse_display_formulas(result: Any) -> dict[str, Any]:
    """Preserve short split equations that normal-cache reuse cannot reconstruct."""

    existing = {item.frame_id for item in result.standalone_formulas}
    unit_for_frame = {
        frame_id: unit
        for unit in result.units
        for frame_id in unit.frame_ids
    }
    promoted: list[dict[str, Any]] = []
    equation_number_re = re.compile(r"\[\d+(?:\.\d+)+\]")
    operator_re = re.compile(r"[=×⋅∑∫√≤≥/]")

    for page in result.layout.pages:
        for frame in page.frames:
            if not frame.translatable or frame.id in existing:
                continue
            owner = unit_for_frame.get(frame.id)
            if owner is None or owner.frame_ids != [frame.id]:
                continue
            text = " ".join(frame.text.split())
            if not operator_re.search(text):
                continue
            prose_words = re.findall(r"[A-Za-z]{2,}", text)
            if len(prose_words) > 14:
                continue

            direct_equation = bool(equation_number_re.search(text))
            split_neighbor_ids: list[str] = []
            if not direct_equation:
                for neighbor in page.frames:
                    if neighbor.id == frame.id or neighbor.translatable:
                        continue
                    vertical_overlap = max(
                        0.0,
                        min(frame.bbox[3], neighbor.bbox[3])
                        - max(frame.bbox[1], neighbor.bbox[1]),
                    )
                    if vertical_overlap <= 0:
                        continue
                    neighbor_text = " ".join(neighbor.text.split())
                    if (
                        equation_number_re.search(neighbor_text)
                        or operator_re.search(neighbor_text)
                    ):
                        split_neighbor_ids.append(neighbor.id)

            if not direct_equation and not split_neighbor_ids:
                continue
            frame.translatable = False
            frame.role = "formula"
            normalized = normalized_math_frame(frame)
            result.standalone_formulas.append(
                FormulaFrame(
                    frame_id=frame.id,
                    page=frame.page,
                    bbox=frame.bbox,
                    source_text=normalized.text,
                    reasons=("normal-cache-reuse-display-recovery",),
                    score=4,
                )
            )
            existing.add(frame.id)
            promoted.append(
                {
                    "frame_id": frame.id,
                    "page": frame.page,
                    "source_text": normalized.text,
                    "split_neighbor_ids": split_neighbor_ids,
                }
            )

    return {
        "promoted_formula_count": len(promoted),
        "promoted_pages": sorted({item["page"] for item in promoted}),
        "promoted_formulas": promoted,
    }


def run(args: argparse.Namespace) -> int:
    if not args.pdf.exists():
        raise base.PipelineError(f"Input PDF not found: {args.pdf}")
    if not args.normal_out.exists():
        raise base.PipelineError(f"Normal output directory not found: {args.normal_out}")

    normal_manifest = _load_json(args.normal_out / "manifest.json")
    normal_page_count = int(normal_manifest.get("page_count") or 0)

    print(f"extract math-aware fixed layout: {args.pdf}")
    extracted_layout = layout_base.extract_layout(args.pdf)
    if normal_page_count != extracted_layout.page_count:
        raise base.PipelineError(
            "Normal cache and source PDF page counts differ: "
            f"{normal_page_count} != {extracted_layout.page_count}."
        )
    trace_normalization_count = normalize_trace_math_layout(
        extracted_layout, args.pdf
    )
    result = analyze_and_protect_layout(
        extracted_layout, args.formula_sensitivity
    )
    result.font_normalization_count += trace_normalization_count
    recovery_promotions = promote_reuse_display_formulas(result)

    normal_units = _load_normal_units(args.normal_out)
    translations, reuse_stats = reuse_normal_translations(
        result.units,
        normal_units,
        args.normal_out,
        result.unit_protections,
    )
    reuse_stats["display_formula_recovery"] = recovery_promotions
    args.out.mkdir(parents=True, exist_ok=True)
    batches = layout_base.build_translation_batches(
        result.units, 1200, 10000
    )
    citation_groups = layout_base.build_citation_groups(
        result.layout, result.units
    )
    layout_base.save_layout_artifacts(
        args.out, result.layout, result.units, batches
    )
    layout_base.save_citation_artifacts(args.out, citation_groups)
    (args.out / "book.en.md").write_text(
        math_base.math_source_markdown(result),
        encoding="utf-8",
    )
    protection_report = result.as_report()
    protection_report["reuse_display_recovery"] = recovery_promotions
    (args.out / "math_protection.json").write_text(
        json.dumps(protection_report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    manifest = {
        "schema_version": layout_base.LAYOUT_SCHEMA_VERSION,
        "pipeline": "math-preserve-local-normal-cache-reuse",
        "input_pdf": str(args.pdf),
        "normal_output": str(args.normal_out),
        "page_count": result.layout.page_count,
        "semantic_unit_count": len(result.units),
        "cross_page_unit_count": sum(
            1 for unit in result.units if unit.crosses_page
        ),
        "batch_count": len(batches),
        "standalone_formula_count": len(result.standalone_formulas),
        "inline_math_token_count": result.token_count,
        "formula_sensitivity": args.formula_sensitivity,
        "api_calls": 0,
    }
    (args.out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (args.out / "normal_cache_reuse_report.json").write_text(
        json.dumps(reuse_stats, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (args.out / "book.zh.md").write_text(
        math_base.math_translated_markdown(result, translations),
        encoding="utf-8",
    )

    standalone_frame_ids = {
        item.frame_id for item in result.standalone_formulas
    }
    render_units = [
        unit
        for unit in result.units
        if not unit.frame_ids
        or not all(
            frame_id in standalone_frame_ids for frame_id in unit.frame_ids
        )
    ]
    citation_groups = layout_base.build_citation_groups(
        result.layout, render_units
    )
    pdf_render_units, pdf_translations, overlap_stats = (
        math_base._math_render_units_with_overlap_reflow(
            result.layout,
            render_units,
            translations,
            dense_overlap_reflow=args.layout_dense_overlap_reflow,
        )
    )
    margin_stats = math_base._expand_body_frames_into_page_margins(
        result.layout,
        args.layout_body_margin_expansion,
        args.layout_min_page_margin,
    )

    pdf_path = args.pdf_output or (args.out / "book.zh.pdf")
    temporary_pdf_path = pdf_path.with_name(f".{pdf_path.name}.rendering")
    if temporary_pdf_path.exists():
        temporary_pdf_path.unlink()
    layout_font = math_base._default_math_font(args.layout_font)
    math_fallback_font = math_base._default_math_fallback_font()
    render_font, pre_subset_font = math_base._pre_subset_layout_font(
        layout_font,
        args.out,
        [
            *pdf_translations.values(),
            *(
                frame.text
                for page in result.layout.pages
                for frame in page.frames
                if frame.translatable
            ),
        ],
    )
    print(
        "local cache mapping: "
        f"{reuse_stats['exact_frame_unit_matches']} exact, "
        f"{reuse_stats['composite_cross_page_units']} composite"
    )
    print(
        "standalone formulas preserved: "
        f"{len(result.standalone_formulas)}"
    )

    with contextlib.ExitStack() as stack:
        stack.enter_context(
            math_base._math_rendering_context(
                math_fallback_font, render_font
            )
        )
        stack.enter_context(math_base._bounded_memory_math_pdf_context())
        layout_report = layout_base.compose_preserved_pdf(
            args.pdf,
            temporary_pdf_path,
            result.layout,
            pdf_render_units,
            pdf_translations,
            font_path=render_font,
            min_font_size=args.layout_min_font_size,
            min_font_ratio=args.layout_min_font_ratio,
            line_height=args.layout_line_height,
            secondary_min_font_size=args.layout_secondary_min_font_size,
            secondary_min_font_ratio=args.layout_secondary_min_font_ratio,
            complex_background_policy=args.complex_background_policy,
            citation_groups=citation_groups,
            citation_translations={},
            citation_stats={"mode": "normal-cache-reuse", "refreshed": 0},
        )

    formula_overlay = math_base._restore_redacted_formula_spans(
        args.pdf,
        temporary_pdf_path,
        result,
        layout_report,
        math_fallback_font,
    )
    validation = validate_math_output(
        args.pdf,
        temporary_pdf_path,
        result,
        translations,
        render_font or Path(layout_report["font"]),
        fallback_fonts=[math_fallback_font] if math_fallback_font else [],
        restored_formula_frames=formula_overlay["restored_formula_frame_ids"],
    )
    os.replace(temporary_pdf_path, pdf_path)
    validation["validated_pdf"] = str(pdf_path)
    layout_report["output_pdf"] = str(pdf_path)
    layout_report["fonts_subset"] = False
    layout_report["font_subsetting_skipped"] = "bounded-memory math render"
    layout_report["pre_subset_font"] = pre_subset_font
    layout_report["translation_reuse"] = reuse_stats
    layout_report["math"] = {
        "protection_version": MATH_PROTECTION_VERSION,
        "prompt_version": "normal-cache-reuse-no-math-prompt",
        "formula_overlay": formula_overlay,
        "overlap_reflow": overlap_stats,
        "margin_expansion": margin_stats,
        **validation,
    }
    (args.out / "layout_report.json").write_text(
        json.dumps(layout_report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    math_report = {
        "mode": "local-normal-cache-reuse",
        "translation_token_checks_passed": False,
        "reuse": reuse_stats,
        "output_validation": validation,
        "note": (
            "This is a local math-aware re-render of an earlier normal translation. "
            "It is not equivalent to a fresh math-prompt translation."
        ),
    }
    (args.out / "math_report.json").write_text(
        json.dumps(math_report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"wrote local math-aware re-render: {pdf_path}")
    print(
        "math QA: "
        f"standalone={validation['standalone_formula_checks']}, "
        f"inline={validation['inline_formula_checks']}, "
        f"checks={'passed' if validation['checks_passed'] else 'needs review'}"
    )
    return 0


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Locally re-render a completed normal PDF translation with "
            "math-aware standalone formula preservation."
        )
    )
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--normal-out", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pdf-output", type=Path)
    parser.add_argument(
        "--formula-sensitivity",
        choices=("conservative", "balanced", "aggressive"),
        default="balanced",
    )
    parser.add_argument("--layout-font", type=Path)
    parser.add_argument("--layout-min-font-size", type=float, default=6.0)
    parser.add_argument("--layout-min-font-ratio", type=float, default=0.65)
    parser.add_argument("--layout-line-height", type=float, default=1.18)
    parser.add_argument(
        "--layout-secondary-min-font-size", type=float, default=5.0
    )
    parser.add_argument(
        "--layout-secondary-min-font-ratio", type=float, default=0.55
    )
    parser.add_argument(
        "--layout-body-margin-expansion", type=float, default=0.0
    )
    parser.add_argument("--layout-min-page-margin", type=float, default=54.0)
    parser.add_argument(
        "--layout-dense-overlap-reflow", action="store_true"
    )
    parser.add_argument(
        "--complex-background-policy",
        choices=("skip", "fill"),
        default="skip",
    )
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    return run(parse_args(argv))


if __name__ == "__main__":
    try:
        raise SystemExit(main(sys.argv[1:]))
    except (base.PipelineError, layout_base.LayoutError) as exc:
        raise SystemExit(f"error: {exc}") from exc
