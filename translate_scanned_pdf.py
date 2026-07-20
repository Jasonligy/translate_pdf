#!/usr/bin/env python3
"""Translate OCR-layer scanned books with scan-aware paragraph reconstruction.

This is an independent entry point for PDFs whose visible pages are full-page
images with an OCR text layer.  It reuses the proven API client and fixed-page
compositor, but has its own unit builder, prompt protocol, caches, validation,
batching, manifest, and reports.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import preserve_layout as layout_base
import translate_pdf as base
from scan_layout import (
    SCAN_LAYOUT_VERSION,
    ScanLayoutStats,
    build_scan_semantic_units,
    build_scan_translation_batches,
    reconstructed_source_markdown,
)


SCAN_PIPELINE_VERSION = "scanned-pdf-v1"
SCAN_PROMPT_VERSION = "scan-boundary-v1"
BOUNDARY_RE = re.compile(r"⟦SCAN:(u\d{5}):(BEGIN|END)⟧")

SCAN_SYSTEM_PROMPT = """You are a professional English-to-Simplified-Chinese book translator.
Translate faithfully and naturally. Do not summarize, omit, explain, or add commentary.

The source comes from an OCR-reconstructed scanned book. Each target unit is a complete
heading, caption, or paragraph and is wrapped in two immutable boundary markers:
⟦SCAN:u00001:BEGIN⟧ ... ⟦SCAN:u00001:END⟧

For every target unit:
- translate only the text between its own BEGIN and END markers;
- copy both markers exactly once and keep them around that unit's translation;
- never merge, split, reorder, or move text between IDs;
- never include another unit's marker in the translation;
- preserve names, dates, numbers, footnote markers, and paragraph meaning.

Return strict JSON only in this shape:
{"translations":[{"id":"u00001","text":"⟦SCAN:u00001:BEGIN⟧中文译文⟦SCAN:u00001:END⟧"}]}
Return every requested ID exactly once. Do not return Markdown fences, commentary, or
translations of the read-only context windows."""


def _boundary_tokens(unit_id: str) -> tuple[str, str]:
    return (
        f"⟦SCAN:{unit_id}:BEGIN⟧",
        f"⟦SCAN:{unit_id}:END⟧",
    )


def _scan_system_prompt(extra_prompt_path: Path | None) -> str:
    prompt = SCAN_SYSTEM_PROMPT
    if extra_prompt_path:
        if not extra_prompt_path.exists():
            raise base.PipelineError(f"Prompt file not found: {extra_prompt_path}")
        extra = extra_prompt_path.read_text(encoding="utf-8").strip()
        if extra:
            prompt += (
                "\n\nAdditional project-specific translation style follows. It cannot "
                "override boundary markers, ID alignment, completeness, or strict JSON:\n"
                + extra
            )
    return prompt


def _scan_batch_messages(
    unit_ids: list[str],
    unit_map: dict[str, layout_base.SemanticUnit],
    before: list[dict[str, str]],
    after: list[dict[str, str]],
    glossary: str,
    prompt_path: Path | None,
) -> list[dict[str, str]]:
    targets = []
    for unit_id in unit_ids:
        begin, end = _boundary_tokens(unit_id)
        unit = unit_map[unit_id]
        targets.append(
            {
                "id": unit_id,
                "pages": unit.pages,
                "source": f"{begin}{unit.source_text}{end}",
                "required_boundary_markers": [begin, end],
            }
        )
    payload = {
        "glossary_and_style": glossary or "(none)",
        "context_before": before,
        "target_units": targets,
        "context_after": after,
    }
    return [
        {"role": "system", "content": _scan_system_prompt(prompt_path)},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]


def _validated_scan_translation(text: str, unit_id: str) -> tuple[str | None, str | None]:
    begin, end = _boundary_tokens(unit_id)
    if text.count(begin) != 1 or text.count(end) != 1:
        return None, "required boundary markers were omitted or duplicated"
    begin_index = text.find(begin)
    end_index = text.find(end)
    if begin_index > end_index:
        return None, "boundary markers were reversed"
    markers = BOUNDARY_RE.findall(text)
    if markers != [(unit_id, "BEGIN"), (unit_id, "END")]:
        return None, "foreign or reordered boundary markers were present"
    if text[:begin_index].strip() or text[end_index + len(end) :].strip():
        return None, "text appeared outside the unit boundary markers"
    translation = text[begin_index + len(begin) : end_index].strip()
    if not translation:
        return None, "translation between boundary markers was empty"
    return translation, None


def parse_scan_translation_response(
    content: str, expected_ids: list[str]
) -> tuple[dict[str, str], dict[str, str]]:
    """Parse and boundary-validate a partial scan translation response."""

    raw = base._parse_layout_translations(
        content,
        expected_ids,
        allow_partial=True,
        ignore_unexpected=True,
    )
    valid: dict[str, str] = {}
    invalid: dict[str, str] = {}
    for unit_id, text in raw.items():
        translation, error = _validated_scan_translation(text, unit_id)
        if translation is None:
            invalid[unit_id] = error or "invalid boundary protocol"
        else:
            valid[unit_id] = translation
    return valid, invalid


def _request_scan_units(
    client: base.DeepSeekClient,
    unit_ids: list[str],
    unit_map: dict[str, layout_base.SemanticUnit],
    before: list[dict[str, str]],
    after: list[dict[str, str]],
    glossary: str,
    args: argparse.Namespace,
) -> tuple[dict[str, str], dict[str, Any], float | None, str | None]:
    messages = _scan_batch_messages(
        unit_ids,
        unit_map,
        before,
        after,
        glossary,
        args.prompt,
    )
    request_payload: dict[str, Any] = {
        "model": args.model,
        "messages": messages,
    }
    if args.thinking:
        request_payload["thinking"] = {"type": "enabled"}
        request_payload["reasoning_effort"] = "high"
    else:
        request_payload["thinking"] = {"type": "disabled"}
        request_payload["temperature"] = args.temperature

    response = client.chat_completion(request_payload)
    usage = response.get("usage") or {}
    cost = base.actual_cost_usd(args.model, usage)
    choices = response.get("choices") or []
    if not choices:
        return {}, usage, cost, "DeepSeek response has no choices"
    content = str((choices[0].get("message") or {}).get("content") or "").strip()
    if not content:
        return {}, usage, cost, "DeepSeek returned empty content"
    try:
        parsed, invalid = parse_scan_translation_response(content, unit_ids)
    except base.PipelineError as exc:
        return {}, usage, cost, str(exc)
    error = None
    if invalid:
        preview = ", ".join(
            f"{unit_id}: {reason}" for unit_id, reason in list(invalid.items())[:3]
        )
        error = f"scan boundary validation rejected {len(invalid)} IDs ({preview})"
    return parsed, usage, cost, error


def _translate_scan_with_recovery(
    client: base.DeepSeekClient,
    batch: layout_base.TranslationBatch,
    target_ids: list[str],
    unit_map: dict[str, layout_base.SemanticUnit],
    before: list[dict[str, str]],
    after: list[dict[str, str]],
    glossary: str,
    args: argparse.Namespace,
    on_partial: Callable[[dict[str, str]], None],
) -> tuple[dict[str, str], dict[str, int], float, int]:
    completed: dict[str, str] = {}
    total_usage: dict[str, int] = {}
    total_cost = 0.0
    request_count = 0
    queue: list[list[str]] = [target_ids]

    while queue:
        group = [unit_id for unit_id in queue.pop(0) if unit_id not in completed]
        if not group:
            continue
        remaining = group
        last_error: str | None = None
        for response_attempt in range(args.response_retries + 1):
            parsed, usage, cost, response_error = _request_scan_units(
                client,
                remaining,
                unit_map,
                before,
                after,
                glossary,
                args,
            )
            request_count += 1
            base._add_usage(total_usage, usage)
            total_cost += float(cost or 0)
            last_error = response_error
            new_items = {
                unit_id: translation
                for unit_id, translation in parsed.items()
                if unit_id not in completed
            }
            if new_items:
                completed.update(new_items)
                on_partial(new_items)
            remaining = [
                unit_id for unit_id in remaining if unit_id not in completed
            ]
            if not remaining:
                break
            if response_attempt < args.response_retries:
                preview = ", ".join(remaining[:8])
                reason = f" ({last_error})" if last_error else ""
                print(
                    f"retry scanned batch {batch.index:04d}: "
                    f"{len(remaining)} invalid or omitted IDs{reason}; "
                    f"retrying only {preview}"
                )

        if not remaining:
            continue
        if len(remaining) > 1:
            midpoint = len(remaining) // 2
            left = remaining[:midpoint]
            right = remaining[midpoint:]
            print(
                f"split scanned batch {batch.index:04d}: "
                f"{len(remaining)} unresolved IDs into groups of "
                f"{len(left)} and {len(right)}"
            )
            queue.insert(0, right)
            queue.insert(0, left)
            continue
        reason = f": {last_error}" if last_error else ""
        raise base.PipelineError(
            f"Scanned translation still failed alignment validation for "
            f"{remaining[0]} after {args.response_retries + 1} attempts{reason}"
        )

    return completed, total_usage, total_cost, request_count


def _write_scan_cache(
    translation_dir: Path,
    unit: layout_base.SemanticUnit,
    translation: str,
    context_sha256: str,
    model: str,
) -> None:
    payload = {
        "schema_version": layout_base.LAYOUT_SCHEMA_VERSION,
        "scan_pipeline_version": SCAN_PIPELINE_VERSION,
        "scan_layout_version": SCAN_LAYOUT_VERSION,
        "prompt_version": SCAN_PROMPT_VERSION,
        "unit_id": unit.id,
        "pages": unit.pages,
        "source_sha256": unit.source_sha256,
        "context_sha256": context_sha256,
        "model": model,
        "boundary_validated": True,
        "translation": translation,
        "translated_at": datetime.now(timezone.utc).isoformat(),
    }
    (translation_dir / f"{unit.id}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _load_scan_cache(
    path: Path,
    unit: layout_base.SemanticUnit,
    model: str,
    context_sha256: str | None,
) -> str | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return None
    if (
        payload.get("scan_pipeline_version") != SCAN_PIPELINE_VERSION
        or payload.get("scan_layout_version") != SCAN_LAYOUT_VERSION
        or payload.get("prompt_version") != SCAN_PROMPT_VERSION
        or payload.get("source_sha256") != unit.source_sha256
        or payload.get("model") != model
        or payload.get("boundary_validated") is not True
    ):
        return None
    if (
        context_sha256 is not None
        and payload.get("context_sha256") != context_sha256
    ):
        return None
    translation = str(payload.get("translation") or "").strip()
    return translation or None


def load_scan_translations_for_render(
    units: list[layout_base.SemanticUnit], out_dir: Path, model: str
) -> dict[str, str]:
    translation_dir = out_dir / "layout" / "translations"
    translations: dict[str, str] = {}
    missing: list[str] = []
    for unit in units:
        translation = _load_scan_cache(
            translation_dir / f"{unit.id}.json",
            unit,
            model,
            None,
        )
        if translation is None:
            missing.append(unit.id)
        else:
            translations[unit.id] = translation
    if missing:
        raise base.PipelineError(
            "Render-only mode needs scan-validated cached translations; "
            "missing or stale IDs: "
            + ", ".join(missing[:12])
            + (f" ({len(missing)} total)" if len(missing) > 12 else "")
        )
    return translations


def translate_scan_batches(
    units: list[layout_base.SemanticUnit],
    batches: list[layout_base.TranslationBatch],
    out_dir: Path,
    glossary: str,
    args: argparse.Namespace,
) -> dict[str, str]:
    api_key = args.api_key or os.environ.get("DEEPSEEK_API_KEY")
    if not api_key and not args.mock:
        raise base.PipelineError("Set DEEPSEEK_API_KEY or pass --api-key.")
    client = (
        base.DeepSeekClient(api_key, args.base_url, args.timeout, args.retries)
        if api_key
        else None
    )
    unit_map = {unit.id: unit for unit in units}
    unit_indexes = {unit.id: index for index, unit in enumerate(units)}
    translation_dir = out_dir / "layout" / "translations"
    batch_output_dir = out_dir / "layout" / "batches" / "zh"
    translation_dir.mkdir(parents=True, exist_ok=True)
    batch_output_dir.mkdir(parents=True, exist_ok=True)
    translations: dict[str, str] = {}
    total_usage: dict[str, int] = {}
    total_cost = 0.0

    for batch in batches:
        start_index = unit_indexes[batch.unit_ids[0]]
        end_index = unit_indexes[batch.unit_ids[-1]] + 1
        before = layout_base.select_context_before(
            units, start_index, translations, args.context_before_tokens
        )
        after = layout_base.select_context_after(
            units, end_index, args.context_after_tokens
        )
        context_payload = {
            "before": before,
            "after": after,
            "glossary": glossary,
            "model": args.model,
            "scan_pipeline_version": SCAN_PIPELINE_VERSION,
            "scan_layout_version": SCAN_LAYOUT_VERSION,
            "prompt_version": SCAN_PROMPT_VERSION,
            "custom_prompt": _scan_system_prompt(args.prompt),
        }
        context_sha256 = base.sha256_text(
            json.dumps(context_payload, ensure_ascii=False, sort_keys=True)
        )
        cached: dict[str, str] = {}
        if not args.force:
            for unit_id in batch.unit_ids:
                value = _load_scan_cache(
                    translation_dir / f"{unit_id}.json",
                    unit_map[unit_id],
                    args.model,
                    context_sha256,
                )
                if value:
                    cached[unit_id] = value

        if len(cached) == len(batch.unit_ids):
            translations.update(cached)
            metadata_path = batch_output_dir / f"{batch.index:04d}.json"
            try:
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            except (FileNotFoundError, json.JSONDecodeError, OSError):
                metadata = {}
            if (
                metadata.get("context_sha256") == context_sha256
                and metadata.get("unit_ids") == batch.unit_ids
            ):
                base._add_usage(total_usage, metadata.get("usage") or {})
                total_cost += float(
                    metadata.get("estimated_or_actual_cost_usd") or 0
                )
            print(
                f"skip scanned batch {batch.index:04d}/{len(batches):04d}: "
                "already translated and boundary-validated"
            )
            continue

        translations.update(cached)
        pending_ids = [
            unit_id for unit_id in batch.unit_ids if unit_id not in cached
        ]
        print(
            f"translate scanned batch {batch.index:04d}/{len(batches):04d}: "
            f"{len(pending_ids)}/{len(batch.unit_ids)} pending paragraphs, "
            f"{batch.word_count} words"
        )

        def cache_partial(items: dict[str, str]) -> None:
            for unit_id, translation in items.items():
                _write_scan_cache(
                    translation_dir,
                    unit_map[unit_id],
                    translation,
                    context_sha256,
                    args.model,
                )

        if args.mock:
            result = {
                unit_id: f"【扫描模拟译文】{unit_map[unit_id].source_text}"
                for unit_id in pending_ids
            }
            messages = _scan_batch_messages(
                pending_ids,
                unit_map,
                before,
                after,
                glossary,
                args.prompt,
            )
            usage = {
                "prompt_tokens": base.estimate_source_tokens(
                    messages[1]["content"]
                ),
                "completion_tokens": base.estimate_chinese_output_tokens(
                    "\n".join(
                        unit_map[unit_id].source_text
                        for unit_id in pending_ids
                    )
                ),
            }
            cost = base.estimate_cost_usd(
                args.model,
                usage["prompt_tokens"],
                usage["completion_tokens"],
            )
            request_count = 0
            cache_partial(result)
        else:
            assert client is not None
            result, usage, cost, request_count = _translate_scan_with_recovery(
                client,
                batch,
                pending_ids,
                unit_map,
                before,
                after,
                glossary,
                args,
                cache_partial,
            )

        base._add_usage(total_usage, usage)
        total_cost += float(cost or 0)
        translations.update(result)
        missing = [
            unit_id
            for unit_id in batch.unit_ids
            if not translations.get(unit_id)
        ]
        if missing:
            raise base.PipelineError(
                "Scan recovery ended with missing IDs: "
                + ", ".join(missing[:8])
            )
        metadata = {
            "batch": batch.index,
            "unit_ids": batch.unit_ids,
            "context_sha256": context_sha256,
            "context_before_ids": [item["id"] for item in before],
            "context_after_ids": [item["id"] for item in after],
            "cached_unit_count": len(cached),
            "api_request_count": request_count,
            "usage": usage,
            "estimated_or_actual_cost_usd": cost,
            "boundary_protocol": SCAN_PROMPT_VERSION,
            "translated_at": datetime.now(timezone.utc).isoformat(),
        }
        (batch_output_dir / f"{batch.index:04d}.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    summary = {
        "layout_mode": "scanned-preserve",
        "scan_pipeline_version": SCAN_PIPELINE_VERSION,
        "prompt_tokens": total_usage.get("prompt_tokens", 0),
        "completion_tokens": total_usage.get("completion_tokens", 0),
        "cost_usd": total_cost,
        "unit_count": len(units),
        "batch_count": len(batches),
        "boundary_validated_units": len(translations),
    }
    (out_dir / "usage_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return translations


def _print_scan_estimate(
    units: list[layout_base.SemanticUnit],
    batches: list[layout_base.TranslationBatch],
    stats: ScanLayoutStats,
    model: str,
) -> None:
    source = "\n".join(unit.source_text for unit in units)
    input_tokens = base.estimate_source_tokens(source)
    output_tokens = base.estimate_chinese_output_tokens(source)
    cost = base.estimate_cost_usd(model, input_tokens, output_tokens)
    print("estimate")
    print("  layout: scanned-preserve")
    print(
        f"  scanned pages: {stats.scanned_page_count}/{stats.page_count} "
        f"({stats.scanned_page_ratio:.1%})"
    )
    print(
        f"  OCR frames -> paragraphs: {stats.translatable_frame_count:,} -> "
        f"{stats.semantic_unit_count:,}"
    )
    print(f"  joined OCR frames: {stats.joined_frame_count:,}")
    print(f"  cross-page paragraphs: {stats.cross_page_unit_count:,}")
    print(f"  bounded translation batches: {len(batches):,}")
    print(f"  source words: {sum(unit.word_count for unit in units):,}")
    print(f"  base input tokens: {input_tokens:,} plus context windows")
    print(f"  output tokens: {output_tokens:,}")
    if cost is None:
        print(f"  base cost: unknown pricing for model {model}")
    else:
        print(f"  base cost: ${cost:.6f} with {model}, before repeated context")


def run_scanned_pipeline(args: argparse.Namespace) -> int:
    print(f"extract scan-aware layout: {args.pdf}")
    layout = layout_base.extract_layout(args.pdf)
    raw_source = layout_base.source_markdown(layout)
    units, scan_stats = build_scan_semantic_units(
        layout,
        background_image_coverage=args.background_image_coverage,
    )
    if not units:
        raise base.PipelineError("No scan-aware semantic units were created.")
    if (
        scan_stats.scanned_page_ratio < args.minimum_scanned_page_ratio
        and not args.allow_non_scanned
    ):
        raise base.PipelineError(
            "This does not appear to be a scanned-image PDF: only "
            f"{scan_stats.scanned_page_ratio:.1%} of pages have a full-page image. "
            "Use translate_pdf.py for a digital PDF, or pass --allow-non-scanned."
        )

    batches = build_scan_translation_batches(
        units,
        args.max_words,
        args.max_chars,
        args.max_units_per_batch,
    )
    citation_groups = layout_base.build_citation_groups(layout, units)
    prepared_citations = base.prepare_citation_groups(
        citation_groups,
        layout.frame_map(),
        args.citation_policy,
    )
    layout_base.save_layout_artifacts(args.out, layout, units, batches)
    layout_base.save_citation_artifacts(args.out, citation_groups)
    (args.out / "book.ocr.raw.md").write_text(raw_source, encoding="utf-8")
    (args.out / "book.en.md").write_text(
        reconstructed_source_markdown(units),
        encoding="utf-8",
    )

    manifest = {
        "scan_pipeline_version": SCAN_PIPELINE_VERSION,
        "scan_layout_version": SCAN_LAYOUT_VERSION,
        "prompt_version": SCAN_PROMPT_VERSION,
        "input_pdf": str(args.pdf),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "batch_count": len(batches),
        "max_units_per_batch": args.max_units_per_batch,
        "citation_group_count": len(citation_groups),
        "citation_policy": args.citation_policy,
        "complex_background_policy": args.complex_background_policy,
        "scan_stats": dataclasses.asdict(scan_stats),
    }
    (args.out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (args.out / "scan_report.json").write_text(
        json.dumps(dataclasses.asdict(scan_stats), ensure_ascii=False, indent=2)
        + "\n",
        encoding="utf-8",
    )
    _print_scan_estimate(units, batches, scan_stats, args.model)
    if args.refresh_citations:
        base.print_citation_estimate(prepared_citations, args.model)
    if args.estimate_only:
        print(f"wrote scan-aware source artifacts under: {args.out}")
        return 0

    glossary = base.read_glossary(args.glossary)
    if args.render_only or args.refresh_citations:
        translations = load_scan_translations_for_render(
            units, args.out, args.model
        )
        print(
            f"loaded {len(translations)} scan-validated cached body translations"
        )
    else:
        translations = translate_scan_batches(
            units, batches, args.out, glossary, args
        )

    citation_translations, citation_stats = base.translate_citation_groups(
        prepared_citations,
        args.out,
        glossary,
        args,
        strict_cache=args.render_only,
    )
    combined_path = args.out / "book.zh.md"
    combined_path.write_text(
        layout_base.translated_markdown(units, translations),
        encoding="utf-8",
    )
    print(f"wrote Chinese Markdown: {combined_path}")

    if not args.no_pdf:
        pdf_path = args.pdf_output or (args.out / "book.zh.pdf")
        report = layout_base.compose_preserved_pdf(
            args.pdf,
            pdf_path,
            layout,
            units,
            translations,
            font_path=args.layout_font,
            min_font_size=args.layout_min_font_size,
            min_font_ratio=args.layout_min_font_ratio,
            line_height=args.layout_line_height,
            secondary_min_font_size=args.layout_secondary_min_font_size,
            secondary_min_font_ratio=args.layout_secondary_min_font_ratio,
            complex_background_policy=args.complex_background_policy,
            citation_groups=citation_groups,
            citation_translations=citation_translations,
            citation_stats=citation_stats,
        )
        report["scan_pipeline"] = {
            "pipeline_version": SCAN_PIPELINE_VERSION,
            "layout_version": SCAN_LAYOUT_VERSION,
            "prompt_version": SCAN_PROMPT_VERSION,
            "boundary_validated_units": len(translations),
            **dataclasses.asdict(scan_stats),
        }
        report_path = (
            pdf_path.with_suffix(".layout_report.json")
            if args.pdf_output
            else args.out / "layout_report.json"
        )
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"wrote scan-aware Chinese PDF: {pdf_path}")
        print(
            f"layout report: {report['translated_units']}/"
            f"{report['unit_count']} paragraphs rendered, "
            f"{report['issue_count']} issues, "
            "structural checks="
            f"{'passed' if report['structural']['structural_checks_passed'] else 'failed'}"
        )
        if args.strict_layout and (
            report["issue_count"]
            or not report["structural"]["structural_checks_passed"]
        ):
            raise base.PipelineError(
                f"Strict layout validation failed; see {report_path}"
            )
    return 0


def parse_args(argv: list[str]) -> argparse.Namespace:
    base.load_dotenv(Path(__file__).resolve().parent / ".env")
    base.load_dotenv(Path(".env"))
    parser = argparse.ArgumentParser(
        description=(
            "Translate a scanned English PDF with an OCR text layer into "
            "Simplified Chinese."
        )
    )
    parser.add_argument("pdf", type=Path, help="Input scanned English PDF.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("output/scanned-book-zh"),
        help="Output directory. Default: output/scanned-book-zh",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("DEEPSEEK_MODEL", base.DEFAULT_MODEL),
        help=f"DeepSeek model. Default: {base.DEFAULT_MODEL}.",
    )
    parser.add_argument("--api-key", help="DeepSeek API key.")
    parser.add_argument(
        "--base-url",
        default=os.environ.get("DEEPSEEK_BASE_URL", base.DEFAULT_BASE_URL),
        help="DeepSeek OpenAI-compatible base URL.",
    )
    parser.add_argument("--glossary", type=Path)
    parser.add_argument("--prompt", type=Path)
    parser.add_argument("--max-words", type=int, default=900)
    parser.add_argument("--max-chars", type=int, default=8000)
    parser.add_argument(
        "--max-units-per-batch",
        type=int,
        default=16,
        help="Maximum complete OCR paragraphs in one API request. Default: 16.",
    )
    parser.add_argument("--context-before-tokens", type=int, default=900)
    parser.add_argument("--context-after-tokens", type=int, default=600)
    parser.add_argument(
        "--background-image-coverage",
        type=float,
        default=0.55,
        help="Page-area coverage that identifies a full-page scan image. Default: 0.55.",
    )
    parser.add_argument(
        "--minimum-scanned-page-ratio",
        type=float,
        default=0.25,
        help="Minimum fraction of scanned-image pages required. Default: 0.25.",
    )
    parser.add_argument(
        "--allow-non-scanned",
        action="store_true",
        help="Run even when the input does not meet the scan-page threshold.",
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
        "--citation-policy",
        choices=("hybrid", "preserve", "translate"),
        default="hybrid",
    )
    parser.add_argument("--refresh-citations", action="store_true")
    parser.add_argument("--render-only", action="store_true")
    parser.add_argument("--pdf-output", type=Path)
    parser.add_argument(
        "--complex-background-policy",
        choices=("skip", "fill"),
        default="fill",
        help="Scanned pages require fill to cover source text. Default: fill.",
    )
    parser.add_argument("--strict-layout", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--retries", type=int, default=4)
    parser.add_argument("--response-retries", type=int, default=2)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--thinking", action="store_true")
    parser.add_argument("--estimate-only", action="store_true")
    parser.add_argument("--no-pdf", action="store_true")
    parser.add_argument("--mock", action="store_true")
    return parser.parse_args(argv)


def _validate_args(args: argparse.Namespace) -> None:
    if not args.pdf.exists():
        raise base.PipelineError(f"Input PDF not found: {args.pdf}")
    if args.max_words < 100:
        raise base.PipelineError("--max-words should be at least 100.")
    if args.max_chars < 1000:
        raise base.PipelineError("--max-chars should be at least 1000.")
    if args.max_units_per_batch < 1:
        raise base.PipelineError("--max-units-per-batch must be positive.")
    if not 0.1 <= args.background_image_coverage <= 1.0:
        raise base.PipelineError(
            "--background-image-coverage must be between 0.1 and 1.0."
        )
    if not 0.0 <= args.minimum_scanned_page_ratio <= 1.0:
        raise base.PipelineError(
            "--minimum-scanned-page-ratio must be between 0 and 1."
        )
    if args.context_before_tokens < 0 or args.context_after_tokens < 0:
        raise base.PipelineError("Context token budgets cannot be negative.")
    if args.response_retries < 0:
        raise base.PipelineError("--response-retries cannot be negative.")
    if args.layout_min_font_size <= 0:
        raise base.PipelineError("--layout-min-font-size must be positive.")
    if not 0.3 <= args.layout_min_font_ratio <= 1.0:
        raise base.PipelineError(
            "--layout-min-font-ratio must be between 0.3 and 1.0."
        )
    if not 0.8 <= args.layout_line_height <= 2.0:
        raise base.PipelineError(
            "--layout-line-height must be between 0.8 and 2.0."
        )
    if args.layout_secondary_min_font_size <= 0:
        raise base.PipelineError(
            "--layout-secondary-min-font-size must be positive."
        )
    if not 0.3 <= args.layout_secondary_min_font_ratio <= 1.0:
        raise base.PipelineError(
            "--layout-secondary-min-font-ratio must be between 0.3 and 1.0."
        )
    if args.render_only and args.refresh_citations:
        raise base.PipelineError(
            "--render-only and --refresh-citations cannot be used together."
        )
    if args.render_only and args.estimate_only:
        raise base.PipelineError(
            "--render-only and --estimate-only cannot be used together."
        )
    if args.render_only and args.no_pdf:
        raise base.PipelineError(
            "--render-only requires PDF generation; remove --no-pdf."
        )


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    _validate_args(args)
    args.out.mkdir(parents=True, exist_ok=True)
    return run_scanned_pipeline(args)


if __name__ == "__main__":
    try:
        raise SystemExit(main(sys.argv[1:]))
    except (base.PipelineError, layout_base.LayoutError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1)
