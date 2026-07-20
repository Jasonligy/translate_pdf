#!/usr/bin/env python3
"""Translate a math PDF to Chinese while protecting formulas and LaTeX structure."""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import html
import http.client
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import preserve_layout as layout_base
import translate_pdf as base
from math_protection import (
    MATH_PROTECTION_VERSION,
    MATH_TOKEN_RE,
    SUBSCRIPT_MAP,
    SUPERSCRIPT_MAP,
    MathProtectionResult,
    UnitMathProtection,
    analyze_and_protect_layout,
    math_tokens_are_valid,
    normalized_math_frame,
    normalize_trace_math_layout,
    protect_prepared_citation_math,
    restore_math_tokens,
    validate_math_output,
)


MATH_PROMPT_VERSION = "math-layout-v1-strict-placeholders"
MATH_FONT_CANDIDATES = [
    Path("/System/Library/Fonts/Supplemental/Arial Unicode.ttf"),
    Path("/Library/Fonts/Arial Unicode.ttf"),
    Path("/usr/share/fonts/truetype/noto/NotoSansMath-Regular.ttf"),
    Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
    Path("/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc"),
]
MATH_FALLBACK_FONT_CANDIDATES = [
    Path("/System/Library/Fonts/Supplemental/STIXTwoMath.otf"),
    Path("/usr/share/fonts/opentype/stix/STIXTwoMath-Regular.otf"),
    Path("/usr/share/fonts/truetype/noto/NotoSansMath-Regular.ttf"),
]
MATH_RICH_TEXT_RE = re.compile(
    r"[\u1d00-\u1d7f\u2190-\u22ff\u27c0-\u2aff\u2070-\u209f]|"
    r"[\U0001d400-\U0001d7ff]|[ℂℍℕℙℚℝℤ⟨⟩]"
)
TEX_OVERSIZED_FONT_RE = re.compile(r"(?:txsy[abc]?|txex)", re.IGNORECASE)
TRANSIENT_MATH_API_ERRORS = (
    http.client.HTTPException,
    ConnectionError,
    json.JSONDecodeError,
)
PROSE_CONTINUATION_WORDS = {
    "clearly",
    "hence",
    "similarly",
    "then",
    "therefore",
    "thus",
}

MATH_SYSTEM_PROMPT = """You are a professional English-to-Simplified-Chinese translator
specialized in mathematics textbooks.

Translate all explanatory prose faithfully and completely. Preserve the formal structure
of theorem-like environments:
- Theorem -> 定理
- Proposition -> 命题
- Definition -> 定义
- Lemma -> 引理
- Corollary -> 推论
- Axiom -> 公理
- Conjecture -> 猜想
- Example -> 例
- Remark -> 注
- Proof -> 证明
- Exercise -> 练习
- Problem -> 问题
- Solution -> 解

Keep each environment label at the beginning of its unit. Do not merge a proposition,
definition, theorem, proof, example, exercise, or solution with a neighboring unit.
Preserve numbering, cross-references, proof-ending marks, paragraph boundaries, and logical
qualification words.

Every token shaped like ⟦M000000⟧ represents protected mathematics, a LaTeX command,
an equation number, or another immutable math mark. Copy every such token exactly once,
unchanged, and in the same order. Never translate, normalize, expand, rewrite, or explain a
protected token. Do not introduce new protected tokens.

Return strict JSON only with this shape:
{"translations":[{"id":"u00001","text":"Chinese translation"}]}
Return every requested target ID exactly once. Do not include Markdown fences, commentary,
or translations of read-only context."""


def _math_system_prompt(extra_prompt_path: Path | None) -> str:
    prompt = MATH_SYSTEM_PROMPT
    if extra_prompt_path:
        if not extra_prompt_path.exists():
            raise base.PipelineError(f"Prompt file not found: {extra_prompt_path}")
        extra = extra_prompt_path.read_text(encoding="utf-8").strip()
        if extra:
            prompt += (
                "\n\nAdditional project-specific style instructions follow. They may not "
                "override formula protection or strict JSON requirements:\n" + extra
            )
    return prompt


def _theorem_metadata(
    result: MathProtectionResult,
) -> dict[str, list[dict[str, str]]]:
    metadata: dict[str, list[dict[str, str]]] = {}
    for item in result.theorem_environments:
        metadata.setdefault(item.unit_id, []).append(
            {"label": item.label, "number": item.number}
        )
    return metadata


def _math_batch_messages(
    unit_ids: list[str],
    unit_map: dict[str, layout_base.SemanticUnit],
    before: list[dict[str, str]],
    after: list[dict[str, str]],
    glossary: str,
    theorem_metadata: dict[str, list[dict[str, str]]],
    extra_prompt_path: Path | None,
) -> list[dict[str, str]]:
    target = [
        {
            "id": unit_id,
            "pages": unit_map[unit_id].pages,
            "structure": theorem_metadata.get(unit_id, []),
            "source": unit_map[unit_id].source_text,
            "required_math_tokens_exactly_once": MATH_TOKEN_RE.findall(
                unit_map[unit_id].source_text
            ),
        }
        for unit_id in unit_ids
    ]
    payload = {
        "glossary_and_style": glossary or "(none)",
        "context_before": before,
        "target_units": target,
        "context_after": after,
    }
    return [
        {"role": "system", "content": _math_system_prompt(extra_prompt_path)},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]


def _token_payload(protection: UnitMathProtection) -> dict[str, str]:
    return {item.token: item.source for item in protection.tokens}


def _write_math_cache(
    translation_dir: Path,
    unit: layout_base.SemanticUnit,
    protection: UnitMathProtection,
    protected_translation: str,
    context_sha256: str,
    model: str,
    sensitivity: str,
) -> None:
    valid, error = math_tokens_are_valid(protected_translation, protection)
    if not valid:
        raise base.PipelineError(
            f"Refusing to cache invalid math translation for {unit.id}: {error}"
        )
    restored = restore_math_tokens(protected_translation, protection)
    payload = {
        "schema_version": layout_base.LAYOUT_SCHEMA_VERSION,
        "math_protection_version": MATH_PROTECTION_VERSION,
        "math_prompt_version": MATH_PROMPT_VERSION,
        "formula_sensitivity": sensitivity,
        "unit_id": unit.id,
        "pages": unit.pages,
        "source_sha256": unit.source_sha256,
        "context_sha256": context_sha256,
        "model": model,
        "protected_tokens": _token_payload(protection),
        "protected_translation": protected_translation,
        "translation": restored,
        "translated_at": datetime.now(timezone.utc).isoformat(),
    }
    (translation_dir / f"{unit.id}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _load_math_cache(
    path: Path,
    unit: layout_base.SemanticUnit,
    protection: UnitMathProtection,
    context_sha256: str | None,
    model: str,
    sensitivity: str,
) -> str | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return None
    if (
        payload.get("math_protection_version") != MATH_PROTECTION_VERSION
        or payload.get("math_prompt_version") != MATH_PROMPT_VERSION
        or payload.get("formula_sensitivity") != sensitivity
        or payload.get("source_sha256") != unit.source_sha256
        or payload.get("model") != model
        or payload.get("protected_tokens") != _token_payload(protection)
    ):
        return None
    if context_sha256 is not None and payload.get("context_sha256") != context_sha256:
        return None
    translation = str(payload.get("protected_translation") or "").strip()
    valid, _ = math_tokens_are_valid(translation, protection)
    return translation if translation and valid else None


def _request_math_units(
    client: base.DeepSeekClient,
    unit_ids: list[str],
    unit_map: dict[str, layout_base.SemanticUnit],
    protections: dict[str, UnitMathProtection],
    before: list[dict[str, str]],
    after: list[dict[str, str]],
    glossary: str,
    theorem_metadata: dict[str, list[dict[str, str]]],
    args: argparse.Namespace,
) -> tuple[
    dict[str, str],
    dict[str, tuple[str, str]],
    dict[str, Any],
    float | None,
    str | None,
]:
    messages = _math_batch_messages(
        unit_ids,
        unit_map,
        before,
        after,
        glossary,
        theorem_metadata,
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
        return {}, {}, usage, cost, "DeepSeek response has no choices"
    content = str((choices[0].get("message") or {}).get("content") or "").strip()
    if not content:
        return {}, {}, usage, cost, "DeepSeek returned empty content"
    try:
        parsed = base._parse_layout_translations(
            content,
            unit_ids,
            allow_partial=True,
            ignore_unexpected=True,
        )
    except base.PipelineError as exc:
        return {}, {}, usage, cost, str(exc)

    valid: dict[str, str] = {}
    invalid: dict[str, tuple[str, str]] = {}
    token_errors: list[str] = []
    for unit_id, translation in parsed.items():
        is_valid, error = math_tokens_are_valid(
            translation, protections[unit_id]
        )
        if is_valid:
            valid[unit_id] = translation
        else:
            token_error = error or "protected token mismatch"
            invalid[unit_id] = (translation, token_error)
            token_errors.append(f"{unit_id}: {token_error}")
    response_error = "; ".join(token_errors[:4]) if token_errors else None
    return valid, invalid, usage, cost, response_error


def _request_math_token_repair(
    client: base.DeepSeekClient,
    unit_id: str,
    unit: layout_base.SemanticUnit,
    protection: UnitMathProtection,
    draft: str,
    token_error: str,
    args: argparse.Namespace,
) -> tuple[str | None, dict[str, Any], float | None, str | None]:
    required_tokens = [item.token for item in protection.tokens]
    messages = [
        {
            "role": "system",
            "content": (
                "Repair one English-to-Simplified-Chinese mathematics translation. "
                "Preserve the meaning and Chinese fluency, but make the smallest "
                "possible edit so every required protected token appears exactly "
                "once. Never alter a protected token. Do not add explanations. "
                "If natural Chinese would repeat a protected expression, keep "
                "the token only at its first occurrence and use an anaphor such "
                "as 该点、该函数、or 其余指标 for the later mention. Count every "
                "required token before returning the answer. "
                'Return strict JSON only: {"translations":[{"id":"u00001",'
                '"text":"repaired Chinese"}]}.'
            ),
        },
        {
            "role": "user",
            "content": json.dumps(
                {
                    "id": unit_id,
                    "source": unit.source_text,
                    "rejected_chinese_draft": draft,
                    "validation_error": token_error,
                    "required_math_tokens_exactly_once": required_tokens,
                },
                ensure_ascii=False,
            ),
        },
    ]
    request_payload: dict[str, Any] = {
        "model": args.model,
        "messages": messages,
        "thinking": {"type": "disabled"},
        "temperature": 0,
    }
    response = client.chat_completion(request_payload)
    usage = response.get("usage") or {}
    cost = base.actual_cost_usd(args.model, usage)
    choices = response.get("choices") or []
    if not choices:
        return None, usage, cost, "repair response has no choices"
    content = str((choices[0].get("message") or {}).get("content") or "").strip()
    try:
        parsed = base._parse_layout_translations(
            content,
            [unit_id],
            allow_partial=False,
            ignore_unexpected=True,
        )
    except base.PipelineError as exc:
        return None, usage, cost, f"repair response: {exc}"
    repaired = parsed.get(unit_id, "")
    valid, error = math_tokens_are_valid(repaired, protection)
    if not valid:
        return None, usage, cost, f"repair response: {error}"
    return repaired, usage, cost, None


def _translate_math_with_recovery(
    client: base.DeepSeekClient,
    batch: layout_base.TranslationBatch,
    target_ids: list[str],
    unit_map: dict[str, layout_base.SemanticUnit],
    protections: dict[str, UnitMathProtection],
    before: list[dict[str, str]],
    after: list[dict[str, str]],
    glossary: str,
    theorem_metadata: dict[str, list[dict[str, str]]],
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
            request_count += 1
            try:
                parsed, invalid, usage, cost, response_error = (
                    _request_math_units(
                        client,
                        remaining,
                        unit_map,
                        protections,
                        before,
                        after,
                        glossary,
                        theorem_metadata,
                        args,
                    )
                )
            except TRANSIENT_MATH_API_ERRORS as exc:
                last_error = (
                    f"transient API read error "
                    f"({type(exc).__name__}: {exc})"
                )
                if response_attempt < args.response_retries:
                    print(
                        f"retry math batch {batch.index:04d}: "
                        f"{len(remaining)} unresolved IDs ({last_error})"
                    )
                    time.sleep(min(30, 2**response_attempt))
                continue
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
            if len(remaining) == 1 and remaining[0] in invalid:
                unit_id = remaining[0]
                draft, token_error = invalid[unit_id]
                request_count += 1
                try:
                    repaired, repair_usage, repair_cost, repair_error = (
                        _request_math_token_repair(
                            client,
                            unit_id,
                            unit_map[unit_id],
                            protections[unit_id],
                            draft,
                            token_error,
                            args,
                        )
                    )
                except TRANSIENT_MATH_API_ERRORS as exc:
                    repaired = None
                    repair_usage = {}
                    repair_cost = None
                    repair_error = (
                        f"transient repair API read error "
                        f"({type(exc).__name__}: {exc})"
                    )
                base._add_usage(total_usage, repair_usage)
                total_cost += float(repair_cost or 0)
                if repaired:
                    repaired_item = {unit_id: repaired}
                    completed.update(repaired_item)
                    on_partial(repaired_item)
                    remaining = []
                elif repair_error:
                    last_error = (
                        f"{last_error}; {repair_error}"
                        if last_error
                        else repair_error
                    )
            if not remaining:
                break
            if response_attempt < args.response_retries:
                reason = f" ({last_error})" if last_error else ""
                print(
                    f"retry math batch {batch.index:04d}: "
                    f"{len(remaining)} unresolved or token-invalid IDs{reason}"
                )

        if not remaining:
            continue
        if len(remaining) > 1:
            midpoint = len(remaining) // 2
            queue.insert(0, remaining[midpoint:])
            queue.insert(0, remaining[:midpoint])
            print(
                f"split math batch {batch.index:04d}: {len(remaining)} unresolved "
                "IDs into smaller requests"
            )
            continue
        reason = f": {last_error}" if last_error else ""
        raise base.PipelineError(
            f"Math translation for {remaining[0]} still has missing or changed "
            f"formula tokens after {args.response_retries + 1} attempts{reason}"
        )

    return completed, total_usage, total_cost, request_count


def translate_math_batches(
    result: MathProtectionResult,
    batches: list[layout_base.TranslationBatch],
    out_dir: Path,
    glossary: str,
    args: argparse.Namespace,
) -> dict[str, str]:
    units = result.units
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
    theorem_metadata = _theorem_metadata(result)
    translation_dir = out_dir / "layout" / "translations"
    batch_output_dir = out_dir / "layout" / "math_batches" / "zh"
    translation_dir.mkdir(parents=True, exist_ok=True)
    batch_output_dir.mkdir(parents=True, exist_ok=True)
    translations: dict[str, str] = {}
    prompt_tokens = 0
    completion_tokens = 0
    total_cost = 0.0
    total_requests = 0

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
            "math_prompt_version": MATH_PROMPT_VERSION,
            "math_protection_version": MATH_PROTECTION_VERSION,
            "formula_sensitivity": args.formula_sensitivity,
            "system_prompt": _math_system_prompt(args.prompt),
        }
        context_sha256 = layout_base.sha256_text(
            json.dumps(context_payload, ensure_ascii=False, sort_keys=True)
        )
        cached: dict[str, str] = {}
        if not args.force:
            for unit_id in batch.unit_ids:
                cached_value = _load_math_cache(
                    translation_dir / f"{unit_id}.json",
                    unit_map[unit_id],
                    result.unit_protections[unit_id],
                    context_sha256,
                    args.model,
                    args.formula_sensitivity,
                )
                if cached_value:
                    cached[unit_id] = cached_value
        translations.update(cached)
        pending_ids = [
            unit_id for unit_id in batch.unit_ids if unit_id not in cached
        ]
        if not pending_ids:
            print(
                f"skip math batch {batch.index:04d}/{len(batches):04d}: "
                "already translated"
            )
            continue

        print(
            f"translate math batch {batch.index:04d}/{len(batches):04d}: "
            f"{len(pending_ids)}/{len(batch.unit_ids)} pending units, "
            f"{batch.word_count} words"
        )

        def cache_partial(items: dict[str, str]) -> None:
            for unit_id, translation in items.items():
                _write_math_cache(
                    translation_dir,
                    unit_map[unit_id],
                    result.unit_protections[unit_id],
                    translation,
                    context_sha256,
                    args.model,
                    args.formula_sensitivity,
                )

        request_count = 0
        if args.mock:
            translated = {
                unit_id: f"【模拟数学译文】{unit_map[unit_id].source_text}"
                for unit_id in pending_ids
            }
            messages = _math_batch_messages(
                pending_ids,
                unit_map,
                before,
                after,
                glossary,
                theorem_metadata,
                args.prompt,
            )
            usage = {
                "prompt_tokens": base.estimate_source_tokens(
                    messages[1]["content"]
                ),
                "completion_tokens": base.estimate_chinese_output_tokens(
                    "\n".join(
                        unit_map[unit_id].source_text for unit_id in pending_ids
                    )
                ),
            }
            cost = base.estimate_cost_usd(
                args.model,
                usage["prompt_tokens"],
                usage["completion_tokens"],
            )
            cache_partial(translated)
        else:
            assert client is not None
            translated, usage, cost, request_count = (
                _translate_math_with_recovery(
                    client,
                    batch,
                    pending_ids,
                    unit_map,
                    result.unit_protections,
                    before,
                    after,
                    glossary,
                    theorem_metadata,
                    args,
                    cache_partial,
                )
            )

        translations.update(translated)
        prompt_tokens += int(usage.get("prompt_tokens") or 0)
        completion_tokens += int(usage.get("completion_tokens") or 0)
        total_cost += float(cost or 0)
        total_requests += request_count
        batch_metadata = {
            "batch": batch.index,
            "unit_ids": batch.unit_ids,
            "context_sha256": context_sha256,
            "cached_unit_count": len(cached),
            "api_request_count": request_count,
            "usage": usage,
            "estimated_or_actual_cost_usd": cost,
            "translated_at": datetime.now(timezone.utc).isoformat(),
        }
        (batch_output_dir / f"{batch.index:04d}.json").write_text(
            json.dumps(batch_metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    missing = [unit.id for unit in units if not translations.get(unit.id)]
    if missing:
        raise base.PipelineError(
            "Math translation ended with missing unit IDs: "
            + ", ".join(missing[:12])
        )
    summary = {
        "layout_mode": "math-preserve",
        "math_prompt_version": MATH_PROMPT_VERSION,
        "math_protection_version": MATH_PROTECTION_VERSION,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cost_usd": total_cost,
        "api_request_count": total_requests,
        "unit_count": len(units),
        "batch_count": len(batches),
        "protected_math_token_count": result.token_count,
    }
    (out_dir / "usage_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return translations


def load_math_translations_for_render(
    result: MathProtectionResult,
    out_dir: Path,
    model: str,
) -> dict[str, str]:
    translation_dir = out_dir / "layout" / "translations"
    translations: dict[str, str] = {}
    missing: list[str] = []
    for unit in result.units:
        value = _load_math_cache(
            translation_dir / f"{unit.id}.json",
            unit,
            result.unit_protections[unit.id],
            None,
            model,
            result.sensitivity,
        )
        if value:
            translations[unit.id] = value
        else:
            missing.append(unit.id)
    if missing:
        raise base.PipelineError(
            "Render-only mode needs valid math translation caches; missing or "
            "stale IDs: "
            + ", ".join(missing[:12])
            + (f" ({len(missing)} total)" if len(missing) > 12 else "")
        )
    return translations


def restore_all_translations(
    result: MathProtectionResult,
    protected_translations: dict[str, str],
) -> dict[str, str]:
    restored: dict[str, str] = {}
    for unit in result.units:
        translation = protected_translations.get(unit.id, "")
        if not translation:
            raise base.PipelineError(f"Missing protected translation for {unit.id}")
        try:
            restored[unit.id] = restore_math_tokens(
                translation, result.unit_protections[unit.id]
            )
        except ValueError as exc:
            raise base.PipelineError(
                f"Invalid math placeholders for {unit.id}: {exc}"
            ) from exc
        original = result.unit_protections[unit.id].original_source.strip()
        if (
            len(original) <= 4
            and result.unit_protections[unit.id].tokens
            and re.search(r"[A-Za-z]{2,}", original) is None
        ):
            restored[unit.id] = original
    return restored


def _bbox_union(
    frames: list[layout_base.LayoutFrame],
) -> tuple[float, float, float, float]:
    return (
        min(frame.bbox[0] for frame in frames),
        min(frame.bbox[1] for frame in frames),
        max(frame.bbox[2] for frame in frames),
        max(frame.bbox[3] for frame in frames),
    )


def _unit_bbox(
    unit: layout_base.SemanticUnit,
    frame_map: dict[str, layout_base.LayoutFrame],
) -> tuple[float, float, float, float]:
    return _bbox_union([frame_map[frame_id] for frame_id in unit.frame_ids])


def _unit_horizontal_overlap_ratio(
    first: tuple[float, float, float, float],
    second: tuple[float, float, float, float],
) -> float:
    overlap = max(0.0, min(first[2], second[2]) - max(first[0], second[0]))
    return overlap / max(0.1, min(first[2] - first[0], second[2] - second[0]))


def _unit_vertical_overlap(
    first: tuple[float, float, float, float],
    second: tuple[float, float, float, float],
) -> float:
    return max(0.0, min(first[3], second[3]) - max(first[1], second[1]))


def _vertical_gap(
    first: tuple[float, float, float, float],
    second: tuple[float, float, float, float],
) -> float:
    if first[3] < second[1]:
        return second[1] - first[3]
    if second[3] < first[1]:
        return first[1] - second[3]
    return 0.0


def _is_disconnected_prose_formula_frame(
    frame: layout_base.LayoutFrame,
) -> bool:
    if frame.role != "formula" or len(frame.line_bboxes) < 2:
        return False
    line_widths = [bbox[2] - bbox[0] for bbox in frame.line_bboxes]
    if not line_widths:
        return False
    total_width = frame.bbox[2] - frame.bbox[0]
    if total_width <= max(line_widths) * 2.2:
        return False
    words = {word.casefold() for word in re.findall(r"[A-Za-z]{2,}", frame.text)}
    return bool(words & PROSE_CONTINUATION_WORDS)


def _math_render_units_with_overlap_reflow(
    layout: layout_base.LayoutDocument,
    units: list[layout_base.SemanticUnit],
    translations: dict[str, str],
    dense_overlap_reflow: bool = False,
) -> tuple[list[layout_base.SemanticUnit], dict[str, str], dict[str, Any]]:
    """Merge math-extraction overlap clusters into one render-only flow box."""

    frame_map = layout.frame_map()
    anchors_by_page: dict[int, list[layout_base.LayoutFrame]] = {}
    dense_pages = _dense_body_overlap_pages(layout) if dense_overlap_reflow else set()
    for page in layout.pages:
        anchors = [
            frame
            for frame in page.frames
            if _is_disconnected_prose_formula_frame(frame)
        ]
        if anchors:
            anchors_by_page[page.number] = anchors
    if not anchors_by_page and not dense_pages:
        return units, translations, {
            "merged_overlap_clusters": 0,
            "merged_overlap_units": 0,
            "merged_overlap_pages": [],
            "dense_overlap_pages": [],
        }

    clusters_by_first: dict[str, list[layout_base.SemanticUnit]] = {}
    skipped: set[str] = set()
    pages: set[int] = set()

    for page in layout.pages:
        anchors = anchors_by_page.get(page.number)
        dense_page = page.number in dense_pages
        if not anchors and not dense_page:
            continue
        candidates = [
            unit
            for unit in units
            if unit.pages == [page.number]
            and unit.frame_ids
            and unit.id not in skipped
            and all(
                frame_map[frame_id].role == "body"
                and frame_map[frame_id].translatable
                and frame_map[frame_id].rotation == 0
                for frame_id in unit.frame_ids
            )
        ]
        candidates.sort(
            key=lambda unit: (
                _unit_bbox(unit, frame_map)[1],
                _unit_bbox(unit, frame_map)[0],
            )
        )
        index = 0
        while index < len(candidates):
            cluster = [candidates[index]]
            cluster_bbox = _unit_bbox(candidates[index], frame_map)
            index += 1
            while index < len(candidates):
                next_unit = candidates[index]
                next_bbox = _unit_bbox(next_unit, frame_map)
                font_size = max(
                    1.0,
                    max(
                        frame_map[frame_id].font_size
                        for member in cluster
                        for frame_id in member.frame_ids
                    ),
                )
                overlaps_vertically = _unit_vertical_overlap(
                    cluster_bbox, next_bbox
                ) >= max(2.0, font_size * 0.30)
                overlaps_column = (
                    _unit_horizontal_overlap_ratio(cluster_bbox, next_bbox) >= 0.35
                )
                if not (overlaps_vertically and overlaps_column):
                    break
                cluster.append(next_unit)
                cluster_frames = [
                    frame_map[frame_id]
                    for member in cluster
                    for frame_id in member.frame_ids
                ]
                cluster_bbox = _bbox_union(cluster_frames)
                index += 1
            min_cluster_size = 2 if dense_page else 3
            if len(cluster) < min_cluster_size:
                continue
            if dense_page and len(cluster) == 2 and any(
                member.char_count <= 12 for member in cluster
            ):
                continue
            if not dense_page and not any(
                _unit_vertical_overlap(cluster_bbox, anchor.bbox) > 0.0
                or _vertical_gap(cluster_bbox, anchor.bbox)
                <= max(8.0, anchor.font_size * 1.2)
                for anchor in anchors
            ):
                continue
            first = cluster[0]
            clusters_by_first[first.id] = cluster
            skipped.update(member.id for member in cluster[1:])
            pages.add(page.number)

    if not clusters_by_first:
        return units, translations, {
            "merged_overlap_clusters": 0,
            "merged_overlap_units": 0,
            "merged_overlap_pages": [],
            "dense_overlap_pages": sorted(dense_pages),
        }

    render_units: list[layout_base.SemanticUnit] = []
    render_translations = dict(translations)
    for unit in units:
        if unit.id in skipped:
            continue
        cluster = clusters_by_first.get(unit.id)
        if not cluster:
            render_units.append(unit)
            continue
        frame_ids = [
            frame_id for member in cluster for frame_id in member.frame_ids
        ]
        cluster_frames = [frame_map[frame_id] for frame_id in frame_ids]
        union_bbox = _bbox_union(cluster_frames)
        first_frame = frame_map[frame_ids[0]]
        first_frame.bbox = union_bbox
        first_frame.line_bboxes = [union_bbox]
        first_frame.lines = [
            layout_base._join_lines(frame.text for frame in cluster_frames)
        ]
        first_frame.text = first_frame.lines[0]
        first_frame.alignment = "left"
        tiny_bbox = (
            union_bbox[0],
            union_bbox[1],
            union_bbox[0] + 1.0,
            union_bbox[1] + 1.0,
        )
        for frame_id in frame_ids[1:]:
            frame = frame_map[frame_id]
            frame.bbox = tiny_bbox
            frame.line_bboxes = [tiny_bbox]
            frame.lines = [""]
            frame.text = ""
        merged_id = "mathflow_" + "_".join(member.id for member in cluster)
        merged_translation = "\n\n".join(
            translations.get(member.id, "").strip() for member in cluster
        ).strip()
        render_translations[merged_id] = merged_translation
        render_units.append(
            dataclasses.replace(
                unit,
                id=merged_id,
                frame_ids=frame_ids,
                source_text="\n\n".join(member.source_text for member in cluster),
                source_sha256=layout_base.sha256_text(
                    "\n\n".join(member.source_text for member in cluster)
                ),
                word_count=sum(member.word_count for member in cluster),
                char_count=sum(member.char_count for member in cluster),
                crosses_page=False,
            )
        )

    return render_units, render_translations, {
        "merged_overlap_clusters": len(clusters_by_first),
        "merged_overlap_units": sum(
            len(cluster) for cluster in clusters_by_first.values()
        ),
        "merged_overlap_pages": sorted(pages),
        "dense_overlap_pages": sorted(dense_pages),
    }


def _dense_body_overlap_pages(layout: layout_base.LayoutDocument) -> set[int]:
    pages: set[int] = set()
    for page in layout.pages:
        formula_count = sum(1 for frame in page.frames if frame.role == "formula")
        frames = [
            frame
            for frame in page.frames
            if frame.role == "body"
            and frame.translatable
            and frame.rotation == 0
            and frame.text.strip()
            and frame.bbox[1] > page.height * 0.10
            and frame.bbox[3] < page.height * 0.94
        ]
        if formula_count > max(12, len(frames) * 0.60):
            continue
        frames.sort(key=lambda frame: (frame.bbox[1], frame.bbox[0]))
        overlap_count = 0
        overlap_total = 0.0
        for first, second in zip(frames, frames[1:]):
            vertical_overlap = _unit_vertical_overlap(first.bbox, second.bbox)
            horizontal_overlap = _unit_horizontal_overlap_ratio(
                first.bbox, second.bbox
            )
            if vertical_overlap >= 3.0 and horizontal_overlap >= 0.45:
                overlap_count += 1
                overlap_total += vertical_overlap
        if overlap_count >= 10 or overlap_total >= 160.0:
            pages.add(page.number)
    return pages


def _expand_body_frames_into_page_margins(
    layout: layout_base.LayoutDocument,
    expansion_points: float,
    min_page_margin: float,
) -> dict[str, Any]:
    """Widen body render boxes into page margins without changing font size."""

    if expansion_points <= 0:
        return {
            "enabled": False,
            "expansion_points": 0,
            "min_page_margin": min_page_margin,
            "expanded_frames": 0,
            "expanded_pages": [],
        }
    expanded_frames = 0
    expanded_pages: set[int] = set()
    for page in layout.pages:
        left_limit = max(0.0, min_page_margin)
        right_limit = max(left_limit + 1.0, page.width - min_page_margin)
        for frame in page.frames:
            if (
                frame.role != "body"
                or not frame.translatable
                or frame.rotation != 0
                or not frame.text.strip()
                or frame.bbox[1] < page.height * 0.10
                or frame.bbox[3] > page.height * 0.94
            ):
                continue
            x0, y0, x1, y1 = frame.bbox
            new_x0 = max(left_limit, x0 - expansion_points)
            new_x1 = min(right_limit, x1 + expansion_points)
            if new_x0 >= x0 - 0.01 and new_x1 <= x1 + 0.01:
                continue
            frame.bbox = (new_x0, y0, new_x1, y1)
            frame.line_bboxes = [
                (
                    max(left_limit, bbox[0] - expansion_points),
                    bbox[1],
                    min(right_limit, bbox[2] + expansion_points),
                    bbox[3],
                )
                for bbox in frame.line_bboxes
            ]
            expanded_frames += 1
            expanded_pages.add(page.number)
    return {
        "enabled": True,
        "expansion_points": expansion_points,
        "min_page_margin": min_page_margin,
        "expanded_frames": expanded_frames,
        "expanded_pages": sorted(expanded_pages),
    }


def math_source_markdown(result: MathProtectionResult) -> str:
    parts: list[str] = []
    for page in result.layout.pages:
        page_parts: list[str] = []
        for frame in page.frames:
            if frame.role == "formula":
                page_parts.append(f"<!-- preserved formula {frame.id} -->")
                page_parts.append(normalized_math_frame(frame).text)
            elif frame.translatable:
                page_parts.append(frame.text)
        if page_parts:
            parts.append(f"<!-- page {page.number} -->")
            parts.extend(page_parts)
    return "\n\n".join(parts).strip() + "\n"


def math_translated_markdown(
    result: MathProtectionResult,
    translations: dict[str, str],
) -> str:
    unit_map = {unit.id: unit for unit in result.units}
    unit_for_frame = {
        frame_id: unit.id
        for unit in result.units
        for frame_id in unit.frame_ids
    }
    emitted_units: set[str] = set()
    parts: list[str] = []
    for page in result.layout.pages:
        page_parts: list[str] = []
        for frame in page.frames:
            if frame.role == "formula":
                page_parts.append(f"<!-- preserved formula {frame.id} -->")
                page_parts.append(normalized_math_frame(frame).text)
                continue
            unit_id = unit_for_frame.get(frame.id)
            if not unit_id or unit_id in emitted_units:
                continue
            emitted_units.add(unit_id)
            unit = unit_map[unit_id]
            page_parts.append(
                f"<!-- unit {unit_id}; pages {','.join(map(str, unit.pages))} -->"
            )
            page_parts.append(translations[unit_id].strip())
        if page_parts:
            parts.append(f"<!-- page {page.number} -->")
            parts.extend(page_parts)
    return "\n\n".join(parts).strip() + "\n"


def _default_math_font(explicit: Path | None) -> Path | None:
    if explicit:
        if not explicit.exists():
            raise base.PipelineError(f"Layout font not found: {explicit}")
        return explicit
    for candidate in MATH_FONT_CANDIDATES:
        if candidate.exists():
            return candidate
    return None


def _default_math_fallback_font() -> Path | None:
    for candidate in MATH_FALLBACK_FONT_CANDIDATES:
        if candidate.exists():
            return candidate
    return None


def _pre_subset_layout_font(
    source_font: Path | None,
    out_dir: Path,
    text_values: list[str],
) -> tuple[Path | None, dict[str, Any]]:
    """Create a small render font containing only glyphs used by this book."""

    if source_font is None:
        return None, {"enabled": False, "reason": "no explicit layout font"}
    characters = {
        char for value in text_values for char in value if not char.isspace()
    }
    characters.update(
        "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
        " .,;:!?()[]{}+-=<>/\\'\""
    )
    font_dir = out_dir / "layout" / "fonts"
    font_dir.mkdir(parents=True, exist_ok=True)
    suffix = source_font.suffix if source_font.suffix.lower() in {".otf", ".ttf"} else ".ttf"
    subset_path = font_dir / f"layout-cjk.subset{suffix}"
    temporary_path = subset_path.with_name(f".{subset_path.name}.tmp")
    if temporary_path.exists():
        temporary_path.unlink()
    try:
        from fontTools import subset as font_subset

        options = font_subset.Options()
        options.layout_features = "*"
        options.name_IDs = ["*"]
        options.name_legacy = True
        options.name_languages = ["*"]
        font = font_subset.load_font(str(source_font), options)
        subsetter = font_subset.Subsetter(options=options)
        subsetter.populate(unicodes={ord(char) for char in characters})
        subsetter.subset(font)
        font_subset.save_font(font, str(temporary_path), options)
        os.replace(temporary_path, subset_path)
    except Exception as exc:
        if temporary_path.exists():
            temporary_path.unlink()
        return source_font, {
            "enabled": False,
            "reason": f"{type(exc).__name__}: {exc}",
            "source_font": str(source_font),
        }
    return subset_path, {
        "enabled": True,
        "method": "fonttools-pre-subset",
        "source_font": str(source_font),
        "render_font": str(subset_path),
        "requested_character_count": len(characters),
        "source_size_bytes": source_font.stat().st_size,
        "render_size_bytes": subset_path.stat().st_size,
    }


_SUPERSCRIPT_REVERSE = {
    rendered: source for source, rendered in SUPERSCRIPT_MAP.items()
}
_SUBSCRIPT_REVERSE = {
    rendered: source for source, rendered in SUBSCRIPT_MAP.items()
}


def _math_rich_html(text: str) -> str:
    """Convert Unicode script runs to compact HTML markup."""

    parts: list[str] = []
    script_kind: str | None = None
    script_chars: list[str] = []

    def flush_script() -> None:
        nonlocal script_kind, script_chars
        if script_kind and script_chars:
            parts.append(
                f"<{script_kind}>"
                + html.escape("".join(script_chars))
                + f"</{script_kind}>"
            )
        script_kind = None
        script_chars = []

    for char in text:
        if char in _SUPERSCRIPT_REVERSE:
            kind = "sup"
            value = _SUPERSCRIPT_REVERSE[char]
        elif char in _SUBSCRIPT_REVERSE:
            kind = "sub"
            value = _SUBSCRIPT_REVERSE[char]
        else:
            flush_script()
            parts.append("<br/>" if char == "\n" else html.escape(char))
            continue
        if script_kind != kind:
            flush_script()
            script_kind = kind
        script_chars.append(value)
    flush_script()
    return "".join(parts)


@contextlib.contextmanager
def _math_rendering_context(
    math_font: Path | None,
    primary_font_path: Path | None = None,
):
    """Temporarily add math glyph fallback without changing the prose pipeline."""

    original_draw_segment = layout_base._draw_segment
    original_html_css = layout_base._html_css
    if math_font is None:
        yield
        return
    primary_font = None
    if primary_font_path is not None:
        try:
            primary_font = layout_base.fitz.Font(
                fontfile=str(primary_font_path)
            )
        except Exception:
            primary_font = None

    def math_html_css(
        font_file: str,
        font_size: float,
        line_height: float,
        color: int,
        alignment: str = "left",
    ):
        css, archive = original_html_css(
            font_file, font_size, line_height, color, alignment
        )
        archive.add(str(math_font), path=math_font.name)
        css = (
            f'@font-face {{font-family: math-fallback; src: url("{math_font.name}");}} '
            + css.replace(
                "font-family: layout;",
                "font-family: layout, math-fallback;",
            )
        )
        return css, archive

    def draw_math_segment(
        page,
        frame,
        segment,
        font_name: str,
        font_file: str | None,
        line_height: float,
    ) -> None:
        text = str(segment.get("text") or "")
        markers = [str(item) for item in segment.get("citation_markers", [])]
        needs_fallback = (
            any(
                not char.isspace()
                and primary_font.has_glyph(ord(char)) == 0
                for char in text
            )
            if primary_font is not None
            else MATH_RICH_TEXT_RE.search(text) is not None
        )
        if (
            not text
            or not font_file
            or frame.rotation != 0
            or (not markers and not needs_fallback)
        ):
            original_draw_segment(
                page,
                frame,
                segment,
                font_name,
                font_file,
                line_height,
            )
            return

        alignment = (
            frame.alignment
            if frame.role in {"heading", "header", "footer", "caption"}
            else "left"
        )
        css, archive = math_html_css(
            font_file,
            float(segment["font_size"]),
            line_height,
            frame.color,
            alignment,
        )
        content = (
            layout_base._citation_html(text, markers)
            if markers
            else _math_rich_html(text)
        )
        spare_height, scale = page.insert_htmlbox(
            layout_base.fitz.Rect(segment["rect"]),
            content,
            css=css,
            archive=archive,
            scale_low=0.92,
        )
        if spare_height >= 0.0 and scale >= 0.919:
            segment["math_fallback_font"] = str(math_font)
            segment["rich_scale"] = scale
            segment["effective_font_size"] = float(segment["font_size"]) * scale
            return
        original_draw_segment(
            page,
            frame,
            segment,
            font_name,
            font_file,
            line_height,
        )

    layout_base._html_css = math_html_css
    layout_base._draw_segment = draw_math_segment
    try:
        yield
    finally:
        layout_base._draw_segment = original_draw_segment
        layout_base._html_css = original_html_css


@contextlib.contextmanager
def _bounded_memory_math_pdf_context():
    """Skip PyMuPDF's high-memory whole-book font subsetting in math mode."""

    original_subset_fonts = layout_base.fitz.Document.subset_fonts

    def skip_subset_fonts(_document, *args, **kwargs) -> None:
        return None

    layout_base.fitz.Document.subset_fonts = skip_subset_fonts
    try:
        yield
    finally:
        layout_base.fitz.Document.subset_fonts = original_subset_fonts


def _compact_pdf_copy(pdf_path: Path) -> tuple[Path, dict[str, Any]]:
    """Write a font-subsetted delivery copy without rasterizing page content."""

    compact_path = pdf_path.with_name(
        f"{pdf_path.stem}.compact{pdf_path.suffix}"
    )
    temporary_path = compact_path.with_name(f".{compact_path.name}.tmp")
    if temporary_path.exists():
        temporary_path.unlink()
    original_size = pdf_path.stat().st_size
    try:
        with layout_base.fitz.open(pdf_path) as document:
            subset_bytes = int(document.subset_fonts(fallback=True) or 0)
            document.save(
                temporary_path,
                garbage=4,
                deflate=True,
                clean=True,
            )
        os.replace(temporary_path, compact_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()

    compact_size = compact_path.stat().st_size
    return compact_path, {
        "enabled": True,
        "method": "font-subset-lossless",
        "output_pdf": str(compact_path),
        "original_size_bytes": original_size,
        "compact_size_bytes": compact_size,
        "bytes_saved": original_size - compact_size,
        "size_ratio": round(compact_size / max(1, original_size), 6),
        "subset_font_bytes_saved_before_pdf_compression": subset_bytes,
    }


def _horizontal_overlap_ratio(
    first: tuple[float, float, float, float],
    second: tuple[float, float, float, float],
) -> float:
    overlap = max(0.0, min(first[2], second[2]) - max(first[0], second[0]))
    return overlap / max(0.1, min(first[2] - first[0], second[2] - second[0]))


def _vertical_overlap_ratio(
    first: tuple[float, float, float, float],
    second: tuple[float, float, float, float],
) -> float:
    overlap = max(0.0, min(first[3], second[3]) - max(first[1], second[1]))
    return overlap / max(0.1, min(first[3] - first[1], second[3] - second[1]))


def _horizontal_frame_distance(
    first: tuple[float, float, float, float],
    second: tuple[float, float, float, float],
) -> float:
    if first[2] < second[0]:
        return second[0] - first[2]
    if second[2] < first[0]:
        return first[0] - second[2]
    return 0.0


def _span_vertical_overlap_ratio(
    first: tuple[float, float, float, float],
    second: tuple[float, float, float, float],
) -> float:
    overlap = max(0.0, min(first[3], second[3]) - max(first[1], second[1]))
    return overlap / max(0.1, min(first[3] - first[1], second[3] - second[1]))


def _formula_span_rows(spans: list[layout_base.LayoutSpan]) -> list[list[layout_base.LayoutSpan]]:
    rows: list[list[layout_base.LayoutSpan]] = []
    row_boxes: list[tuple[float, float, float, float]] = []
    for span in sorted(spans, key=lambda item: (item.bbox[1], item.bbox[0])):
        target_index: int | None = None
        for index, row_box in enumerate(row_boxes):
            if _span_vertical_overlap_ratio(span.bbox, row_box) >= 0.30:
                target_index = index
                break
        if target_index is None:
            rows.append([span])
            row_boxes.append(span.bbox)
            continue
        rows[target_index].append(span)
        row_box = row_boxes[target_index]
        row_boxes[target_index] = (
            min(row_box[0], span.bbox[0]),
            min(row_box[1], span.bbox[1]),
            max(row_box[2], span.bbox[2]),
            max(row_box[3], span.bbox[3]),
        )
    return rows


def _formula_clip_rect_for_spans(
    frame,
    page_frames,
    page_rect,
    visible: list[layout_base.LayoutSpan],
    reliable: list[layout_base.LayoutSpan],
    delimiter_only: bool,
) -> layout_base.fitz.Rect:
    x0 = min(span.bbox[0] for span in visible)
    x1 = max(span.bbox[2] for span in visible)
    y0 = min(span.bbox[1] for span in reliable)
    y1 = max(span.bbox[3] for span in reliable)
    multiline = y1 - y0 >= frame.font_size * 1.6
    vertical_pad = max(
        1.5,
        frame.font_size * (0.72 if multiline else 0.25),
    )
    top = y0 - vertical_pad
    bottom = y1 + vertical_pad

    vertical_reference = (y0 + y1) / 2 if delimiter_only else y0
    above = [
        other.bbox[3]
        for other in page_frames
        if other.id != frame.id
        and other.translatable
        and other.bbox[3] <= vertical_reference
        and _horizontal_overlap_ratio(frame.bbox, other.bbox) >= 0.15
    ]
    vertical_reference = (y0 + y1) / 2 if delimiter_only else y1
    below = [
        other.bbox[1]
        for other in page_frames
        if other.id != frame.id
        and other.translatable
        and other.bbox[1] >= vertical_reference
        and _horizontal_overlap_ratio(frame.bbox, other.bbox) >= 0.15
    ]
    if above:
        top = max(top, max(above) + 0.4)
    if below:
        bottom = min(bottom, min(below) - 0.4)
    rect = layout_base.fitz.Rect(x0 - 1.5, top, x1 + 1.5, bottom)
    return rect & page_rect


def _standalone_formula_clip_rects(
    frame,
    page_frames,
    page_rect,
) -> list[layout_base.fitz.Rect]:
    """Return tight source clips that exclude neighboring prose frames."""

    visible = [span for span in frame.spans if span.text.strip()]
    if not visible:
        rect = layout_base.fitz.Rect(frame.bbox) & page_rect
        return [] if rect.is_empty else [rect]
    if _is_disconnected_prose_formula_frame(frame):
        math_only = [
            span
            for span in visible
            if not (
                {word.casefold() for word in re.findall(r"[A-Za-z]{2,}", span.text)}
                & PROSE_CONTINUATION_WORDS
            )
        ]
        visible = math_only or visible
    reliable = [
        span
        for span in visible
        if TEX_OVERSIZED_FONT_RE.search(span.font_name) is None
    ]
    delimiter_only = not reliable
    if delimiter_only:
        reliable = [
            span
            for neighbor in page_frames
            if neighbor.id != frame.id
            and neighbor.role == "formula"
            and _horizontal_overlap_ratio(frame.bbox, neighbor.bbox) >= 0.0
            and _horizontal_frame_distance(frame.bbox, neighbor.bbox)
            <= max(36.0, frame.font_size * 4)
            and _vertical_overlap_ratio(frame.bbox, neighbor.bbox) >= 0.25
            for span in neighbor.spans
            if span.text.strip()
            and TEX_OVERSIZED_FONT_RE.search(span.font_name) is None
        ]
    reliable = reliable or visible

    rows = _formula_span_rows(visible)
    if len(rows) > 1:
        total_width = max(span.bbox[2] for span in visible) - min(
            span.bbox[0] for span in visible
        )
        widest_row = max(
            max(span.bbox[2] for span in row) - min(span.bbox[0] for span in row)
            for row in rows
        )
        if total_width > widest_row * 2.2:
            rects: list[layout_base.fitz.Rect] = []
            for row in rows:
                row_reliable = [span for span in reliable if span in row] or row
                rect = _formula_clip_rect_for_spans(
                    frame,
                    page_frames,
                    page_rect,
                    row,
                    row_reliable,
                    delimiter_only,
                )
                if not rect.is_empty:
                    rects.append(rect)
            return rects

    rect = _formula_clip_rect_for_spans(
        frame,
        page_frames,
        page_rect,
        visible,
        reliable,
        delimiter_only,
    )
    return [] if rect.is_empty else [rect]


def _restore_redacted_formula_spans(
    source_pdf: Path,
    pdf_path: Path,
    result: MathProtectionResult,
    layout_report: dict[str, Any],
    math_font: Path | None,
) -> dict[str, Any]:
    """Repaint standalone formulas from tight source-PDF vector clips."""

    stats: dict[str, Any] = {
        "enabled": True,
        "method": "source-vector-clips",
        "font": None,
        "checked_formula_spans": 0,
        "intersecting_formula_spans": 0,
        "restored_formula_spans": 0,
        "restored_formula_frames": 0,
        "split_formula_clip_frames": 0,
        "rasterized_delimiter_frames": 0,
        "restored_formula_frame_ids": [],
    }

    frame_map = result.layout.frame_map()
    restored_frames: set[str] = set()
    with layout_base.fitz.open(source_pdf) as source_document, (
        layout_base.fitz.open(pdf_path)
    ) as document:
        for formula in result.standalone_formulas:
            frame = frame_map.get(formula.frame_id)
            if frame is None or frame.rotation != 0:
                continue
            page = document[formula.page - 1]
            layout_page = result.layout.pages[formula.page - 1]
            clips = _standalone_formula_clip_rects(
                frame,
                layout_page.frames,
                page.rect,
            )
            clips = [
                clip
                for clip in clips
                if not clip.is_empty and clip.width > 0.5 and clip.height > 0.5
            ]
            if not clips:
                continue
            visible_spans = [
                span for span in frame.spans if span.text.strip()
            ]
            reliable_spans = [
                span
                for span in visible_spans
                if TEX_OVERSIZED_FONT_RE.search(span.font_name) is None
            ]
            if len(clips) > 1:
                stats["split_formula_clip_frames"] += 1
            for clip in clips:
                page.draw_rect(
                    clip,
                    color=None,
                    fill=(1.0, 1.0, 1.0),
                    overlay=True,
                )
                if reliable_spans:
                    page.show_pdf_page(
                        clip,
                        source_document,
                        formula.page - 1,
                        clip=clip,
                        overlay=True,
                        keep_proportion=False,
                    )
                else:
                    pixmap = source_document[formula.page - 1].get_pixmap(
                        matrix=layout_base.fitz.Matrix(4, 4),
                        clip=clip,
                        alpha=False,
                    )
                    page.insert_image(
                        clip,
                        pixmap=pixmap,
                        overlay=True,
                    )
                    stats["rasterized_delimiter_frames"] += 1
            span_count = len(
                visible_spans
            )
            stats["checked_formula_spans"] += span_count
            stats["restored_formula_spans"] += span_count
            restored_frames.add(formula.frame_id)
        if stats["restored_formula_spans"]:
            document.saveIncr()
    stats["restored_formula_frames"] = len(restored_frames)
    stats["restored_formula_frame_ids"] = sorted(restored_frames)
    return stats


def _write_math_manifest(
    out_dir: Path,
    args: argparse.Namespace,
    result: MathProtectionResult,
    batches: list[layout_base.TranslationBatch],
    citation_group_count: int,
    citation_math_tokens: int,
) -> None:
    manifest = {
        "schema_version": layout_base.LAYOUT_SCHEMA_VERSION,
        "pipeline": "math-preserve",
        "math_prompt_version": MATH_PROMPT_VERSION,
        "math_protection_version": MATH_PROTECTION_VERSION,
        "input_pdf": str(args.pdf),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "page_count": result.layout.page_count,
        "semantic_unit_count": len(result.units),
        "cross_page_unit_count": sum(
            1 for unit in result.units if unit.crosses_page
        ),
        "batch_count": len(batches),
        "standalone_formula_count": len(result.standalone_formulas),
        "inline_math_token_count": result.token_count,
        "theorem_environment_count": len(result.theorem_environments),
        "formula_sensitivity": args.formula_sensitivity,
        "citation_group_count": citation_group_count,
        "citation_math_token_count": citation_math_tokens,
        "citation_policy": args.citation_policy,
        "context_before_tokens": args.context_before_tokens,
        "context_after_tokens": args.context_after_tokens,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def run_math_pipeline(args: argparse.Namespace) -> int:
    print(f"extract math-aware fixed layout: {args.pdf}")
    extracted_layout = layout_base.extract_layout(args.pdf)
    trace_normalization_count = normalize_trace_math_layout(
        extracted_layout, args.pdf
    )
    result = analyze_and_protect_layout(
        extracted_layout, args.formula_sensitivity
    )
    result.font_normalization_count += trace_normalization_count
    if not result.units:
        raise base.PipelineError("No translatable mathematical prose units were created.")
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
    prepared_citations = base.prepare_citation_groups(
        citation_groups,
        result.layout.frame_map(),
        args.citation_policy,
    )
    math_prepared_citations = []
    citation_math_tokens = 0
    for prepared in prepared_citations:
        protected, count = protect_prepared_citation_math(prepared)
        math_prepared_citations.append(protected)
        citation_math_tokens += count

    batches = layout_base.build_translation_batches(
        result.units, args.max_words, args.max_chars
    )
    layout_base.save_layout_artifacts(
        args.out, result.layout, result.units, batches
    )
    layout_base.save_citation_artifacts(args.out, citation_groups)
    (args.out / "book.en.md").write_text(
        math_source_markdown(result), encoding="utf-8"
    )
    protection_report = result.as_report()
    protection_report["citation_math_token_count"] = citation_math_tokens
    (args.out / "math_protection.json").write_text(
        json.dumps(protection_report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    _write_math_manifest(
        args.out,
        args,
        result,
        batches,
        len(citation_groups),
        citation_math_tokens,
    )

    print("math protection")
    print(f"  standalone formulas preserved: {len(result.standalone_formulas)}")
    print(f"  inline math tokens protected: {result.token_count}")
    print(f"  theorem-style environments: {len(result.theorem_environments)}")
    print(f"  citation math tokens protected: {citation_math_tokens}")
    base.print_layout_estimate(result.units, batches, args.model)
    if args.refresh_citations:
        base.print_citation_estimate(math_prepared_citations, args.model)
    if args.estimate_only:
        print(f"wrote math analysis under: {args.out}")
        return 0

    glossary = base.read_glossary(args.glossary)
    if args.render_only or args.refresh_citations:
        protected_translations = load_math_translations_for_render(
            result, args.out, args.model
        )
        print(f"loaded {len(protected_translations)} cached math translations")
    else:
        protected_translations = translate_math_batches(
            result, batches, args.out, glossary, args
        )
    translations = restore_all_translations(result, protected_translations)

    citation_translations, citation_stats = base.translate_citation_groups(
        math_prepared_citations,
        args.out,
        glossary,
        args,
        strict_cache=args.render_only,
    )
    markdown_path = args.out / "book.zh.md"
    markdown_path.write_text(
        math_translated_markdown(result, translations),
        encoding="utf-8",
    )
    print(f"wrote math-aware Chinese Markdown: {markdown_path}")
    pdf_render_units, pdf_translations, overlap_reflow_stats = (
        _math_render_units_with_overlap_reflow(
            result.layout,
            render_units,
            translations,
            dense_overlap_reflow=args.layout_dense_overlap_reflow,
        )
    )
    if overlap_reflow_stats["merged_overlap_clusters"]:
        print(
            "merged overlapping math layout clusters for render: "
            f"{overlap_reflow_stats['merged_overlap_clusters']} clusters, "
            f"{overlap_reflow_stats['merged_overlap_units']} units"
        )
    margin_expansion_stats = _expand_body_frames_into_page_margins(
        result.layout,
        args.layout_body_margin_expansion,
        args.layout_min_page_margin,
    )
    if margin_expansion_stats["expanded_frames"]:
        print(
            "expanded body render boxes into margins: "
            f"{margin_expansion_stats['expanded_frames']} frames on "
            f"{len(margin_expansion_stats['expanded_pages'])} pages"
        )

    report_payload: dict[str, Any] = {
        "protection": protection_report,
        "translation_token_checks_passed": True,
        "output_validation": None,
    }
    if not args.no_pdf:
        pdf_path = args.pdf_output or (args.out / "book.zh.pdf")
        layout_font = _default_math_font(args.layout_font)
        math_fallback_font = _default_math_fallback_font()
        render_font, pre_subset_font = _pre_subset_layout_font(
            layout_font,
            args.out,
            [
                *pdf_translations.values(),
                *citation_translations.values(),
                *(
                    frame.text
                    for page in result.layout.pages
                    for frame in page.frames
                    if frame.translatable
                ),
            ],
        )
        if pre_subset_font.get("enabled"):
            print(
                "prepared bounded-memory layout font: "
                f"{pre_subset_font['render_size_bytes'] / 1_000_000:.2f} MB"
            )
        with contextlib.ExitStack() as stack:
            stack.enter_context(
                _math_rendering_context(math_fallback_font, render_font)
            )
            stack.enter_context(_bounded_memory_math_pdf_context())
            layout_report = layout_base.compose_preserved_pdf(
                args.pdf,
                pdf_path,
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
                citation_translations=citation_translations,
                citation_stats=citation_stats,
            )
        layout_report["fonts_subset"] = False
        layout_report["font_subsetting_skipped"] = "bounded-memory math render"
        layout_report["pre_subset_font"] = pre_subset_font
        formula_overlay = _restore_redacted_formula_spans(
            args.pdf,
            pdf_path,
            result,
            layout_report,
            math_fallback_font,
        )
        layout_report_path = (
            pdf_path.with_suffix(".layout_report.json")
            if args.pdf_output
            else args.out / "layout_report.json"
        )
        layout_report["math"] = {
            "protection_version": MATH_PROTECTION_VERSION,
            "prompt_version": MATH_PROMPT_VERSION,
            "formula_overlay": formula_overlay,
            "overlap_reflow": overlap_reflow_stats,
            "margin_expansion": margin_expansion_stats,
            "validation_pending": True,
        }
        validation_pdf_path = pdf_path
        compact_stats = None
        if args.compact_pdf:
            validation_pdf_path, compact_stats = _compact_pdf_copy(pdf_path)
            layout_report["compact_pdf"] = compact_stats
        layout_report_path.parent.mkdir(parents=True, exist_ok=True)
        layout_report_path.write_text(
            json.dumps(layout_report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        output_validation = validate_math_output(
            args.pdf,
            validation_pdf_path,
            result,
            translations,
            render_font or Path(layout_report["font"]),
            fallback_fonts=[math_fallback_font] if math_fallback_font else [],
            restored_formula_frames=formula_overlay[
                "restored_formula_frame_ids"
            ],
        )
        output_validation["validated_pdf"] = str(validation_pdf_path)
        layout_report["math"] = {
            "protection_version": MATH_PROTECTION_VERSION,
            "prompt_version": MATH_PROMPT_VERSION,
            "formula_overlay": formula_overlay,
            "overlap_reflow": overlap_reflow_stats,
            "margin_expansion": margin_expansion_stats,
            **output_validation,
        }
        layout_report_path.write_text(
            json.dumps(layout_report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        report_payload["layout"] = {
            "translated_units": layout_report["translated_units"],
            "unit_count": layout_report["unit_count"],
            "issue_count": layout_report["issue_count"],
            "structural_checks_passed": layout_report["structural"][
                "structural_checks_passed"
            ],
        }
        report_payload["output_validation"] = output_validation
        print(f"wrote math-aware fixed-layout Chinese PDF: {pdf_path}")
        if compact_stats:
            print(
                "wrote compact delivery PDF: "
                f"{validation_pdf_path} "
                f"({compact_stats['compact_size_bytes'] / 1_000_000:.2f} MB)"
            )
        print(
            "math QA: "
            f"standalone={output_validation['standalone_formula_checks']}, "
            f"inline={output_validation['inline_formula_checks']}, "
            f"checks={'passed' if output_validation['checks_passed'] else 'failed'}"
        )

        strict_error = None
        if args.strict_layout and (
            layout_report["issue_count"]
            or not layout_report["structural"]["structural_checks_passed"]
        ):
            strict_error = (
                f"Strict layout validation failed; see {layout_report_path}"
            )
        if strict_error is None and args.strict_math and (
            not output_validation["checks_passed"]
            or output_validation["missing_math_glyphs"]
        ):
            strict_error = (
                f"Strict math validation failed; see {args.out / 'math_report.json'}"
            )

    (args.out / "math_report.json").write_text(
        json.dumps(report_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    if not args.no_pdf and strict_error:
        raise base.PipelineError(strict_error)
    return 0


def parse_args(argv: list[str]) -> argparse.Namespace:
    base.load_dotenv(Path(__file__).resolve().parent / ".env")
    base.load_dotenv(Path(".env"))
    parser = argparse.ArgumentParser(
        description=(
            "Translate an English mathematics PDF into Simplified Chinese while "
            "preserving formulas and LaTeX-style structure."
        )
    )
    parser.add_argument("pdf", type=Path, help="Input English mathematics PDF.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("output/math_translated_book"),
        help="Output directory. Default: output/math_translated_book",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("DEEPSEEK_MODEL", base.DEFAULT_MODEL),
        help=f"DeepSeek model. Default: {base.DEFAULT_MODEL}, or DEEPSEEK_MODEL.",
    )
    parser.add_argument(
        "--api-key", help="DeepSeek API key. Defaults to DEEPSEEK_API_KEY."
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get("DEEPSEEK_BASE_URL", base.DEFAULT_BASE_URL),
        help="DeepSeek OpenAI-compatible base URL.",
    )
    parser.add_argument(
        "--glossary",
        type=Path,
        help="Optional mathematical glossary/style guide.",
    )
    parser.add_argument(
        "--prompt",
        type=Path,
        help="Optional extra style instructions; math safety rules remain mandatory.",
    )
    parser.add_argument("--max-words", type=int, default=1200)
    parser.add_argument("--max-chars", type=int, default=10000)
    parser.add_argument("--context-before-tokens", type=int, default=1200)
    parser.add_argument("--context-after-tokens", type=int, default=800)
    parser.add_argument(
        "--formula-sensitivity",
        choices=("conservative", "balanced", "aggressive"),
        default="balanced",
        help="Standalone formula detection sensitivity. Default: balanced.",
    )
    parser.add_argument(
        "--layout-font",
        type=Path,
        help=(
            "Unicode CJK/math font. On macOS, Arial Unicode is selected "
            "automatically when available."
        ),
    )
    parser.add_argument("--layout-min-font-size", type=float, default=6.0)
    parser.add_argument("--layout-min-font-ratio", type=float, default=0.65)
    parser.add_argument("--layout-line-height", type=float, default=1.18)
    parser.add_argument(
        "--layout-body-margin-expansion",
        type=float,
        default=0.0,
        help=(
            "Widen body text render boxes horizontally into page margins by this "
            "many PDF points. Keeps font size unchanged. Default: 0."
        ),
    )
    parser.add_argument(
        "--layout-min-page-margin",
        type=float,
        default=54.0,
        help=(
            "Minimum left/right page margin, in PDF points, when body boxes are "
            "expanded. Default: 54."
        ),
    )
    parser.add_argument(
        "--layout-dense-overlap-reflow",
        action="store_true",
        help=(
            "Merge body units on pages with repeated heavy extracted-frame "
            "overlap before rendering. Useful for math PDFs with script-inflated "
            "body boxes."
        ),
    )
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
    parser.add_argument(
        "--refresh-citations",
        action="store_true",
        help="Translate citation groups with citation and math-token protection.",
    )
    parser.add_argument(
        "--render-only",
        action="store_true",
        help="Render from valid math caches without calling DeepSeek.",
    )
    parser.add_argument("--pdf-output", type=Path)
    parser.add_argument(
        "--compact-pdf",
        action="store_true",
        help=(
            "Also write a lossless font-subsetted *.compact.pdf delivery copy. "
            "This adds a memory-intensive post-render pass."
        ),
    )
    parser.add_argument(
        "--complex-background-policy",
        choices=("skip", "fill"),
        default="skip",
    )
    parser.add_argument("--strict-layout", action="store_true")
    parser.add_argument(
        "--strict-math",
        action="store_true",
        help="Fail on a formula mismatch or missing math glyph.",
    )
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--retries", type=int, default=4)
    parser.add_argument("--response-retries", type=int, default=3)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--thinking", action="store_true")
    parser.add_argument("--estimate-only", action="store_true")
    parser.add_argument("--no-pdf", action="store_true")
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Do not call DeepSeek; preserve source prose for local QA.",
    )
    return parser.parse_args(argv)


def _validate_args(args: argparse.Namespace) -> None:
    if not args.pdf.exists():
        raise base.PipelineError(f"Input PDF not found: {args.pdf}")
    if args.max_words < 100:
        raise base.PipelineError("--max-words should be at least 100.")
    if args.max_chars < 1000:
        raise base.PipelineError("--max-chars should be at least 1000.")
    if args.context_before_tokens < 0 or args.context_after_tokens < 0:
        raise base.PipelineError("Context token budgets cannot be negative.")
    if args.response_retries < 0:
        raise base.PipelineError("--response-retries cannot be negative.")
    if args.layout_min_font_size <= 0:
        raise base.PipelineError("--layout-min-font-size must be positive.")
    if not 0.3 <= args.layout_min_font_ratio <= 1.0:
        raise base.PipelineError("--layout-min-font-ratio must be between 0.3 and 1.")
    if not 0.8 <= args.layout_line_height <= 2.0:
        raise base.PipelineError("--layout-line-height must be between 0.8 and 2.")
    if args.layout_body_margin_expansion < 0:
        raise base.PipelineError("--layout-body-margin-expansion cannot be negative.")
    if args.layout_min_page_margin < 0:
        raise base.PipelineError("--layout-min-page-margin cannot be negative.")
    if args.layout_secondary_min_font_size <= 0:
        raise base.PipelineError(
            "--layout-secondary-min-font-size must be positive."
        )
    if not 0.3 <= args.layout_secondary_min_font_ratio <= 1.0:
        raise base.PipelineError(
            "--layout-secondary-min-font-ratio must be between 0.3 and 1."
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
        raise base.PipelineError("--render-only requires PDF generation.")
    if args.compact_pdf and args.no_pdf:
        raise base.PipelineError("--compact-pdf requires PDF generation.")


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    _validate_args(args)
    args.out.mkdir(parents=True, exist_ok=True)
    return run_math_pipeline(args)


if __name__ == "__main__":
    try:
        raise SystemExit(main(sys.argv[1:]))
    except (base.PipelineError, layout_base.LayoutError) as exc:
        raise SystemExit(f"error: {exc}") from exc
