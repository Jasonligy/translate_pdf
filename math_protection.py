#!/usr/bin/env python3
"""Math-aware PDF text classification, protection, restoration, and QA helpers."""

from __future__ import annotations

import copy
import dataclasses
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import numpy as np

try:
    import pymupdf as fitz
except ImportError:
    import fitz  # type: ignore[no-redef]

from preserve_layout import (
    LayoutDocument,
    LayoutFrame,
    LayoutSpan,
    SemanticUnit,
    build_semantic_units,
    count_words,
    sha256_text,
)


MATH_PROTECTION_VERSION = "math-protection-v2-tex-fonts"
MATH_TOKEN_RE = re.compile(r"⟦M\d{6}⟧")
PROTECTED_CITATION_TOKEN_RE = re.compile(r"⟦P\d{4}⟧")

THEOREM_LABELS = (
    "theorem",
    "proposition",
    "definition",
    "lemma",
    "corollary",
    "axiom",
    "postulate",
    "conjecture",
    "claim",
    "assumption",
    "example",
    "remark",
    "proof",
    "exercise",
    "problem",
    "solution",
)
THEOREM_ENV_RE = re.compile(
    r"^\s*(?P<label>"
    + "|".join(THEOREM_LABELS)
    + r")\b"
    r"(?:\s+(?P<number>(?:[A-Z]\.)?\d+(?:\.\d+)*|[IVXLCDM]+))?"
    r"(?=[\s.:;,)\]}\-–—]|$)",
    re.IGNORECASE,
)
REFERENCE_NUMBER_RE = re.compile(
    r"\b(?:equation|eq\.?|theorem|proposition|definition|lemma|corollary|"
    r"axiom|example|exercise|problem|figure|fig\.?)\s*"
    r"(?P<number>\(?\d+(?:\.\d+)+[a-z]?\)?)",
    re.IGNORECASE,
)
EQUATION_NUMBER_RE = re.compile(r"(?<!\w)(\(\d+(?:\.\d+)*[a-z]?\))\s*$", re.IGNORECASE)
QED_RE = re.compile(r"(?:Q\.?\s*E\.?\s*D\.?|[□■∎])")

LATEX_ENV_RE = re.compile(
    r"\\begin\{(?P<name>[A-Za-z*]+)\}.*?\\end\{(?P=name)\}",
    re.DOTALL,
)
LATEX_DISPLAY_RE = re.compile(
    r"\$\$.*?\$\$|\\\[.*?\\\]|\\\(.*?\\\)|(?<!\\)\$(?!\$).*?(?<!\\)\$",
    re.DOTALL,
)

GREEK_CHARS = (
    "ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ"
    "αβγδεζηθικλμνξοπρστυφχψω"
    "ϑϕϖϱϵ"
)
SUPERSCRIPT_SUBSCRIPT_CHARS = "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎"
MATH_IDENTIFIER_CHARS = GREEK_CHARS + "ℂℕℚℝℤℙℍℓℏ∞∅"
MATH_OPERATORS = (
    "=≠≤≥≈≃≅∼∝∈∉∋∌⊂⊃⊆⊇∪∩∧∨¬∀∃∄"
    "+−±∓×÷⋅∙∘∗∑∏∫∬∭∂∇√∞→←↔⇒⇐⇔↦"
    "⊕⊗⊥∥∠≡∼≺≻≼≽⊢⊨"
)
MATH_FUNCTIONS = {
    "sin",
    "cos",
    "tan",
    "cot",
    "sec",
    "csc",
    "sinh",
    "cosh",
    "tanh",
    "log",
    "ln",
    "exp",
    "det",
    "dim",
    "ker",
    "lim",
    "max",
    "min",
    "sup",
    "inf",
    "gcd",
    "mod",
    "rank",
    "tr",
    "aff",
    "bd",
    "card",
    "cl",
    "cone",
    "conv",
    "dom",
    "int",
    "lin",
    "pos",
    "relint",
    "span",
    "vol",
}
MATH_FONT_RE = re.compile(
    r"(?:math|symbol|cmsy|cmmi|cmex|cmr\d|msam|msbm|"
    r"rtxmi|txmi[ab]?|txsy[abc]?|txex|"
    r"stix(?:int|siz|nonuni|two[- ]?math)|latinmodernmath|"
    r"mathematica|euclid|mt[- ]?extra|minionmath)",
    re.IGNORECASE,
)
ITALIC_FONT_RE = re.compile(r"(?:italic|oblique|slanted)", re.IGNORECASE)

SCRIPT_CAPITALS = dict(
    zip(
        "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
        "𝒜ℬ𝒞𝒟ℰℱ𝒢ℋℐ𝒥𝒦ℒℳ𝒩𝒪𝒫𝒬ℛ𝒮𝒯𝒰𝒱𝒲𝒳𝒴𝒵",
    )
)
DOUBLE_STRUCK_CAPITALS = dict(
    zip(
        "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
        "𝔸𝔹ℂ𝔻𝔼𝔽𝔾ℍ𝕀𝕁𝕂𝕃𝕄ℕ𝕆ℙℚℝ𝕊𝕋𝕌𝕍𝕎𝕏𝕐ℤ",
    )
)
SUPERSCRIPT_MAP = {
    **dict(zip("0123456789+-=()", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾")),
    "−": "⁻",
    **dict(
        zip(
            "abcdefghijklmnoprstuvwxyz",
            "ᵃᵇᶜᵈᵉᶠᵍʰⁱʲᵏˡᵐⁿᵒᵖʳˢᵗᵘᵛʷˣʸᶻ",
        )
    ),
}
SUBSCRIPT_MAP = {
    **dict(zip("0123456789+-=()", "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎")),
    **dict(zip("aehijklmnoprstuvx", "ₐₑₕᵢⱼₖₗₘₙₒₚᵣₛₜᵤᵥₓ")),
}
UNICODE_SCRIPT_CHARS = "".join(
    dict.fromkeys([*SUPERSCRIPT_MAP.values(), *SUBSCRIPT_MAP.values()])
)

# The TX font ToUnicode maps in some TeX-generated PDFs point to unrelated
# characters. These replacements use the embedded font's glyph names.
TEX_FONT_CHAR_MAPS: dict[str, dict[str, str]] = {
    "txsy": {
        "↔": "−",
        "≡": "⟨",
        "⊗": "⟩",
        "∧": "×",
        "∃": "⊕",
        "∼": "′",
        "≈": "©",
        "3": "↦",
        "\\": "∖",
    },
    "txsyc": {
        "!": "≠",
        '"': "∉",
        "#": "⊄",
        "$": "≢",
    },
    "txmia": {"!": "v"},
    "rtxmi": {"µ": "μ"},
    "rtxr": {"∆": "Δ"},
    "txex": {
        "!": "∑",
        '"': "{",
        "#": "}",
        "$": "{",
        "%": "(",
        "&": ")",
        "'": "(",
        "(": ")",
        ")": "∑",
        "*": "(",
        "+": ")",
        "3": "[",
        "4": "]",
        "?": "∫",
        "<": "∩",
        "=": "{",
        ">": "}",
        "F": "√",
        "G": "∏",
    },
}

# The TX italic font exposes a few Greek glyphs through punctuation in its
# ToUnicode map. Glyph IDs disambiguate those cases without changing commas or
# slashes that are genuinely punctuation.
TRACE_GLYPH_UNICODE_MAPS: dict[str, dict[int, str]] = {
    "rtxmi": {
        8: "δ",
        15: "μ",
        22: "φ",
        28: "ϕ",
    },
    "rtxr": {
        1: "Δ",
    },
}

MATH_NAME_PATTERN = "|".join(
    sorted((re.escape(item) for item in MATH_FUNCTIONS), key=len, reverse=True)
)
ATOM = (
    rf"(?:(?:(?:{MATH_NAME_PATTERN})"
    rf"|[A-Za-zℂℕℚℝℤℙℍℓℏ][A-Za-z0-9{GREEK_CHARS}ℂℕℚℝℤℙℍℓℏ]{{0,2}}"
    rf"|[{GREEK_CHARS}][A-Za-z0-9{GREEK_CHARS}]{{0,5}})"
    r"(?:\([^()\n]{1,60}\))?"
    r"|\d+(?:\.\d+)?"
    r"|[∞∅])"
    r"(?:\s*[\^_]\s*(?:\{[^{}\n]{1,30}\}|"
    rf"[A-Za-z0-9{GREEK_CHARS}{SUPERSCRIPT_SUBSCRIPT_CHARS}]+))?"
)
OPERATOR = (
    r"(?:==?|:=|≠|≤|≥|≈|≃|≅|∼|∝|∈|∉|∋|⊂|⊃|⊆|⊇|"
    r"∪|∩|∧|∨|±|∓|×|÷|⋅|∙|∘|∗|→|←|↔|⇒|⇐|⇔|↦|"
    r"\+|−|-|\*|/|\^)"
)
EXPRESSION_RE = re.compile(
    rf"(?<![\w\\]){ATOM}(?:\s*{OPERATOR}\s*{ATOM})+(?![\w\\])"
)
FUNCTION_RE = re.compile(
    r"\b(?:"
    + "|".join(sorted(MATH_FUNCTIONS))
    + r")\s*(?:_[A-Za-z0-9{}]+)?\s*\([^()\n]{1,80}\)",
    re.IGNORECASE,
)


@dataclasses.dataclass(frozen=True)
class MathRange:
    start: int
    end: int
    kind: str
    priority: int


@dataclasses.dataclass(frozen=True)
class MathToken:
    token: str
    source: str
    kind: str


@dataclasses.dataclass(frozen=True)
class FormulaFrame:
    frame_id: str
    page: int
    bbox: tuple[float, float, float, float]
    source_text: str
    reasons: tuple[str, ...]
    score: int


@dataclasses.dataclass(frozen=True)
class TheoremEnvironment:
    unit_id: str
    pages: tuple[int, ...]
    label: str
    number: str
    source_preview: str


@dataclasses.dataclass(frozen=True)
class UnitMathProtection:
    unit_id: str
    pages: tuple[int, ...]
    original_source: str
    protected_source: str
    tokens: tuple[MathToken, ...]

    @property
    def token_map(self) -> dict[str, str]:
        return {item.token: item.source for item in self.tokens}


@dataclasses.dataclass
class MathProtectionResult:
    layout: LayoutDocument
    units: list[SemanticUnit]
    standalone_formulas: list[FormulaFrame]
    unit_protections: dict[str, UnitMathProtection]
    theorem_environments: list[TheoremEnvironment]
    sensitivity: str
    font_normalization_count: int = 0

    @property
    def token_count(self) -> int:
        return sum(len(item.tokens) for item in self.unit_protections.values())

    def as_report(self) -> dict[str, Any]:
        theorem_counts = Counter(item.label for item in self.theorem_environments)
        return {
            "protection_version": MATH_PROTECTION_VERSION,
            "sensitivity": self.sensitivity,
            "standalone_formula_count": len(self.standalone_formulas),
            "inline_math_token_count": self.token_count,
            "font_normalization_count": self.font_normalization_count,
            "protected_unit_count": sum(
                bool(item.tokens) for item in self.unit_protections.values()
            ),
            "theorem_environment_count": len(self.theorem_environments),
            "theorem_environment_counts": dict(sorted(theorem_counts.items())),
            "standalone_formulas": [
                dataclasses.asdict(item) for item in self.standalone_formulas
            ],
            "theorem_environments": [
                dataclasses.asdict(item) for item in self.theorem_environments
            ],
            "unit_protections": {
                unit_id: {
                    "pages": list(item.pages),
                    "original_source": item.original_source,
                    "protected_source": item.protected_source,
                    "tokens": [dataclasses.asdict(token) for token in item.tokens],
                }
                for unit_id, item in self.unit_protections.items()
                if item.tokens
            },
        }


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _is_math_character(char: str) -> bool:
    if char in (
        MATH_OPERATORS
        + MATH_IDENTIFIER_CHARS
        + SUPERSCRIPT_SUBSCRIPT_CHARS
        + UNICODE_SCRIPT_CHARS
    ):
        return True
    codepoint = ord(char)
    if 0x2190 <= codepoint <= 0x22FF:
        return True
    if 0x27C0 <= codepoint <= 0x27EF:
        return True
    if 0x2980 <= codepoint <= 0x2AFF:
        return True
    if 0x1D400 <= codepoint <= 0x1D7FF:
        return True
    return unicodedata.category(char) == "Sm"


def _math_character_ratio(text: str) -> float:
    visible = [char for char in text if not char.isspace()]
    if not visible:
        return 0.0
    return sum(_is_math_character(char) for char in visible) / len(visible)


def _prose_words(text: str) -> list[str]:
    words = re.findall(r"[A-Za-z]{2,}", text)
    return [
        word
        for word in words
        if word.lower() not in MATH_FUNCTIONS
        and word.lower() not in {"dx", "dy", "dz", "iff"}
    ]


def _consume_balanced(text: str, start: int, opening: str, closing: str) -> int:
    if start >= len(text) or text[start] != opening:
        return start
    depth = 0
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if escaped:
            escaped = False
            continue
        if char == "\\":
            escaped = True
            continue
        if char == opening:
            depth += 1
        elif char == closing:
            depth -= 1
            if depth == 0:
                return index + 1
    return start


def _latex_command_ranges(text: str) -> list[MathRange]:
    ranges: list[MathRange] = []
    for match in re.finditer(r"\\[A-Za-z]+[*]?", text):
        end = match.end()
        group_count = 0
        while group_count < 4:
            cursor = end
            while cursor < len(text) and text[cursor].isspace():
                cursor += 1
            if cursor >= len(text) or text[cursor] not in "[{":
                break
            closing = "]" if text[cursor] == "[" else "}"
            consumed = _consume_balanced(text, cursor, text[cursor], closing)
            if consumed == cursor:
                break
            end = consumed
            group_count += 1
        ranges.append(MathRange(match.start(), end, "latex-command", 95))
    return ranges


def _expression_is_plausible(value: str) -> bool:
    compact = value.strip()
    if re.fullmatch(r"[A-Za-z]{2,}-[A-Za-z]{2,}", compact):
        return False
    if re.fullmatch(r"[A-Za-z]{2,}\s*/\s*[A-Za-z]{2,}", compact):
        return False
    return any(char in MATH_OPERATORS + "^_*/" for char in compact)


def find_math_ranges(text: str, *, include_structure: bool = True) -> list[MathRange]:
    """Find conservative LaTeX, equation, math-symbol, and structure ranges."""

    candidates: list[MathRange] = []

    for match in LATEX_ENV_RE.finditer(text):
        candidates.append(MathRange(match.start(), match.end(), "latex-environment", 110))
    for match in LATEX_DISPLAY_RE.finditer(text):
        candidates.append(MathRange(match.start(), match.end(), "latex-math", 105))
    candidates.extend(_latex_command_ranges(text))

    for match in EXPRESSION_RE.finditer(text):
        if _expression_is_plausible(match.group(0)):
            candidates.append(MathRange(match.start(), match.end(), "math-expression", 90))
    for match in FUNCTION_RE.finditer(text):
        candidates.append(MathRange(match.start(), match.end(), "math-function", 72))

    for match in re.finditer(
        rf"[{re.escape(GREEK_CHARS + MATH_IDENTIFIER_CHARS + SUPERSCRIPT_SUBSCRIPT_CHARS + UNICODE_SCRIPT_CHARS)}]+",
        text,
    ):
        candidates.append(MathRange(match.start(), match.end(), "math-symbol", 65))

    for match in QED_RE.finditer(text):
        candidates.append(MathRange(match.start(), match.end(), "proof-end", 92))

    if include_structure:
        theorem = THEOREM_ENV_RE.search(text)
        if theorem and theorem.group("number"):
            candidates.append(
                MathRange(
                    theorem.start("number"),
                    theorem.end("number"),
                    "environment-number",
                    100,
                )
            )
        for match in REFERENCE_NUMBER_RE.finditer(text):
            candidates.append(
                MathRange(
                    match.start("number"),
                    match.end("number"),
                    "cross-reference-number",
                    90,
                )
            )
        equation_number = EQUATION_NUMBER_RE.search(text)
        if equation_number:
            candidates.append(
                MathRange(
                    equation_number.start(1),
                    equation_number.end(1),
                    "equation-number",
                    100,
                )
            )

    return _select_non_overlapping_ranges(candidates)


def _select_non_overlapping_ranges(ranges: Iterable[MathRange]) -> list[MathRange]:
    candidates = sorted(
        (
            item
            for item in ranges
            if item.start >= 0 and item.end > item.start
        ),
        key=lambda item: (-item.priority, -(item.end - item.start), item.start),
    )
    selected: list[MathRange] = []
    for candidate in candidates:
        if any(
            candidate.start < existing.end and existing.start < candidate.end
            for existing in selected
        ):
            continue
        selected.append(candidate)
    return sorted(selected, key=lambda item: (item.start, item.end))


def _merge_adjacent_math_ranges(
    text: str, ranges: list[MathRange]
) -> list[MathRange]:
    mergeable = {
        "math-expression",
        "math-font-span",
        "math-font-run",
        "math-function",
        "math-symbol",
    }
    merged: list[MathRange] = []
    for item in ranges:
        if not merged:
            merged.append(item)
            continue
        previous = merged[-1]
        gap = text[previous.end : item.start]
        if (
            previous.kind in mergeable
            and item.kind in mergeable
            and len(gap) <= 8
            and not re.search(r"[A-Za-z0-9]", gap)
        ):
            merged[-1] = MathRange(
                previous.start,
                item.end,
                (
                    "math-expression"
                    if "math-expression" in {previous.kind, item.kind}
                    else "math-font-run"
                ),
                max(previous.priority, item.priority),
            )
            continue
        merged.append(item)
    expanded: list[MathRange] = []
    for item in merged:
        start = item.start
        end = item.end
        if item.kind in mergeable:
            while start > 0 and text[start - 1] in "([{":
                start -= 1
            while end < len(text) and text[end] in ")]}":
                end += 1
        expanded.append(
            MathRange(start, end, item.kind, item.priority)
        )
    return _select_non_overlapping_ranges(expanded)


def _frame_italic_ratio(frame: LayoutFrame) -> float:
    visible = sum(len(span.text.strip()) for span in frame.spans)
    if not visible:
        return 0.0
    italic = sum(
        len(span.text.strip())
        for span in frame.spans
        if ITALIC_FONT_RE.search(span.font_name)
    )
    return italic / visible


def _span_uses_math_font(
    span: LayoutSpan, *, allow_italic_identifier: bool = True
) -> bool:
    value = span.text.strip()
    if not value:
        return False
    if MATH_FONT_RE.search(span.font_name):
        return True
    compact_identifier = re.fullmatch(
        rf"[A-Za-z{GREEK_CHARS}](?:\([^()\n]{{1,30}}\))?(?:\d+)?",
        value,
    )
    return bool(
        allow_italic_identifier
        and compact_identifier
        and ITALIC_FONT_RE.search(span.font_name)
    )


def _span_is_math(
    span: LayoutSpan,
    frame: LayoutFrame,
    *,
    allow_italic_identifier: bool,
) -> bool:
    value = span.text.strip()
    if not value:
        return False
    if _span_uses_math_font(
        span, allow_italic_identifier=allow_italic_identifier
    ):
        return True
    if any(_is_math_character(char) for char in value):
        return True
    if any(char in GREEK_CHARS + SUPERSCRIPT_SUBSCRIPT_CHARS for char in value):
        return True
    if (
        re.fullmatch(rf"[A-Za-z0-9{GREEK_CHARS}]+", value)
        and span.font_size <= frame.font_size * 0.82
    ):
        return True
    return False


def _font_family(font_name: str) -> str:
    lowered = font_name.casefold()
    for family in ("txsyc", "txsyb", "txsya", "txsy", "txmia", "txex", "rtxmi", "rtxr"):
        if family in lowered:
            return family
    return ""


def _normalize_tex_font_text(text: str, font_name: str) -> str:
    family = _font_family(font_name)
    if not family:
        return text
    if family == "txsyb":
        return "".join(DOUBLE_STRUCK_CAPITALS.get(char, char) for char in text)
    if family == "txsy":
        char_map = TEX_FONT_CHAR_MAPS[family]
        return "".join(
            SCRIPT_CAPITALS.get(char, char_map.get(char, char)) for char in text
        )
    char_map = TEX_FONT_CHAR_MAPS.get(family, {})
    return "".join(char_map.get(char, char) for char in text)


def _replace_frame_span_text(
    frame: LayoutFrame,
    replacements: list[tuple[LayoutSpan, str, str]],
) -> int:
    original_text = frame.text
    cursor = 0
    frame_replacements: list[tuple[int, int, str]] = []
    changed = 0
    for span, old, new in replacements:
        if old == new:
            continue
        start = original_text.find(old, cursor)
        if start < 0:
            core = old.strip()
            start = original_text.find(core, cursor) if core else -1
            if start < 0:
                continue
            new = new.strip()
            old = core
        frame_replacements.append((start, start + len(old), new))
        cursor = start + len(old)
        span.text = new
        changed += 1
    for start, end, new in reversed(frame_replacements):
        frame.text = frame.text[:start] + new + frame.text[end:]
    return changed


def normalize_trace_math_layout(
    layout: LayoutDocument,
    input_pdf: Path,
) -> int:
    """Repair ambiguous TX glyphs using PDF glyph IDs and span coordinates."""

    replacement_count = 0
    with fitz.open(input_pdf) as document:
        for layout_page in layout.pages:
            trace_chars: dict[
                str, list[tuple[str, int, tuple[float, float]]]
            ] = {}
            for trace in document[layout_page.number - 1].get_texttrace():
                family = _font_family(str(trace.get("font") or ""))
                if family not in TRACE_GLYPH_UNICODE_MAPS:
                    continue
                for codepoint, glyph_id, origin, _bbox in trace.get("chars", ()):
                    trace_chars.setdefault(family, []).append(
                        (chr(codepoint), int(glyph_id), tuple(origin))
                    )

            for frame in layout_page.frames:
                replacements: list[tuple[LayoutSpan, str, str]] = []
                for span in frame.spans:
                    family = _font_family(span.font_name)
                    glyph_map = TRACE_GLYPH_UNICODE_MAPS.get(family)
                    if glyph_map is None:
                        continue
                    candidates = [
                        item
                        for item in trace_chars.get(family, [])
                        if span.bbox[0] - 0.75
                        <= item[2][0]
                        <= span.bbox[2] + 0.75
                        and abs(item[2][1] - span.origin[1]) <= 1.5
                    ]
                    if not candidates:
                        continue
                    candidates.sort(key=lambda item: item[2][0])
                    old = span.text
                    cursor = 0
                    parts: list[str] = []
                    for extracted, glyph_id, _origin in candidates:
                        start = old.find(extracted, cursor)
                        if start < 0:
                            continue
                        parts.append(old[cursor:start])
                        replacement = glyph_map.get(glyph_id, extracted)
                        parts.append(replacement)
                        replacement_count += int(replacement != extracted)
                        cursor = start + len(extracted)
                    parts.append(old[cursor:])
                    replacements.append((span, old, "".join(parts)))
                _replace_frame_span_text(frame, replacements)
    return replacement_count


def _horizontal_gap(first: LayoutSpan, second: LayoutSpan) -> float:
    if first.bbox[2] < second.bbox[0]:
        return second.bbox[0] - first.bbox[2]
    if second.bbox[2] < first.bbox[0]:
        return first.bbox[0] - second.bbox[2]
    return 0.0


def _script_position(span: LayoutSpan, frame: LayoutFrame) -> str | None:
    if span.font_size > frame.font_size * 0.84:
        return None
    candidates = [
        candidate
        for candidate in frame.spans
        if candidate is not span
        and candidate.text.strip()
        and candidate.font_size >= frame.font_size * 0.88
        and _horizontal_gap(span, candidate) <= frame.font_size * 5
        and abs(candidate.origin[1] - span.origin[1]) <= frame.font_size * 0.75
    ]
    if not candidates:
        return None
    nearest = min(
        candidates,
        key=lambda candidate: (
            _horizontal_gap(span, candidate),
            abs(candidate.origin[1] - span.origin[1]),
        ),
    )
    baseline_delta = span.origin[1] - nearest.origin[1]
    if baseline_delta <= -frame.font_size * 0.12:
        return "superscript"
    if baseline_delta >= frame.font_size * 0.08:
        return "subscript"
    return None


def _unicode_script(text: str, position: str) -> str:
    if text in {"′", "″", "‴"}:
        return text
    if text and all(
        char in UNICODE_SCRIPT_CHARS or char.isspace() for char in text
    ):
        return text
    char_map = SUPERSCRIPT_MAP if position == "superscript" else SUBSCRIPT_MAP
    converted = "".join(char_map.get(char, char) for char in text)
    if all(char in char_map or char.isspace() for char in text):
        return converted
    opening, closing = (
        ("⁽", "⁾") if position == "superscript" else ("₍", "₎")
    )
    return opening + converted + closing


def _normalized_span_text(span: LayoutSpan, frame: LayoutFrame) -> str:
    raw = span.text
    leading = raw[: len(raw) - len(raw.lstrip())]
    trailing = raw[len(raw.rstrip()) :]
    core = raw.strip()
    if not core:
        return raw
    normalized = _normalize_tex_font_text(core, span.font_name)
    return leading + normalized + trailing


def _normalize_translatable_frame(frame: LayoutFrame) -> int:
    original_text = frame.text
    cursor = 0
    replacements: list[tuple[int, int, str]] = []
    chunks: list[tuple[list[LayoutSpan], str, str]] = []
    allow_italic_identifier = _frame_italic_ratio(frame) < 0.55
    script_positions = [
        (
            _script_position(span, frame)
            if _span_is_math(
                span,
                frame,
                allow_italic_identifier=allow_italic_identifier,
            )
            else None
        )
        for span in frame.spans
    ]
    for index in range(1, len(frame.spans)):
        if script_positions[index] is not None:
            continue
        previous = frame.spans[index - 1]
        current = frame.spans[index]
        if (
            script_positions[index - 1]
            and current.text.strip()
            and current.font_size <= frame.font_size * 0.84
            and abs(previous.font_size - current.font_size) <= 0.5
            and abs(previous.origin[1] - current.origin[1])
            <= frame.font_size * 0.08
            and _horizontal_gap(previous, current) <= frame.font_size * 0.2
        ):
            script_positions[index] = script_positions[index - 1]
    index = 0
    while index < len(frame.spans):
        members = [frame.spans[index]]
        position = script_positions[index]
        following = index + 1
        while (
            position
            and following < len(frame.spans)
            and script_positions[following] == position
            and not members[-1].text[-1:].isspace()
            and not frame.spans[following].text[:1].isspace()
            and _horizontal_gap(members[-1], frame.spans[following])
            <= frame.font_size * 0.2
            and abs(
                members[-1].origin[1] - frame.spans[following].origin[1]
            )
            <= frame.font_size * 0.08
        ):
            members.append(frame.spans[following])
            following += 1

        raw = "".join(span.text for span in members)
        normalized_parts = [
            _normalized_span_text(span, frame) for span in members
        ]
        normalized = "".join(normalized_parts)
        if position:
            leading = normalized[: len(normalized) - len(normalized.lstrip())]
            trailing = normalized[len(normalized.rstrip()) :]
            normalized = (
                leading
                + _unicode_script(normalized.strip(), position)
                + trailing
            )
        chunks.append((members, raw, normalized))
        index = following if position else index + 1

    for members, raw, normalized in chunks:
        if not raw:
            continue
        start = original_text.find(raw, cursor)
        if start < 0:
            core = raw.strip()
            if not core:
                continue
            core_start = original_text.find(core, cursor)
            if core_start < 0:
                core_start = original_text.find(core)
            if core_start < 0:
                continue
            if normalized != raw:
                replacements.append(
                    (core_start, core_start + len(core), normalized.strip())
                )
            cursor = core_start + len(core)
        else:
            if normalized != raw:
                replacements.append((start, start + len(raw), normalized))
            cursor = start + len(raw)

        members[0].text = normalized
        if len(members) > 1:
            members[0].bbox = (
                min(member.bbox[0] for member in members),
                min(member.bbox[1] for member in members),
                max(member.bbox[2] for member in members),
                max(member.bbox[3] for member in members),
            )
        for member in members[1:]:
            member.text = ""

    for start, end, normalized in reversed(replacements):
        frame.text = frame.text[:start] + normalized + frame.text[end:]
    return len(replacements)


def normalize_tex_font_layout(layout: LayoutDocument) -> int:
    """Repair TeX symbol-font extraction in prose that will be redrawn."""

    replacements = 0
    for page in layout.pages:
        for frame in page.frames:
            if frame.translatable:
                replacements += _normalize_translatable_frame(frame)
    return replacements


def normalized_math_frame(frame: LayoutFrame) -> LayoutFrame:
    """Return a normalized copy suitable for redrawing preserved formula spans."""

    normalized = copy.deepcopy(frame)
    _normalize_translatable_frame(normalized)
    return normalized


def _span_ranges_for_unit(
    source: str,
    unit: SemanticUnit,
    frame_map: dict[str, LayoutFrame],
) -> list[MathRange]:
    ranges: list[MathRange] = []
    source_cursor = 0
    for frame_id in unit.frame_ids:
        frame = frame_map[frame_id]
        frame_text = frame.text.strip()
        if not frame_text:
            continue
        frame_start = source.find(frame_text, source_cursor)
        if frame_start < 0:
            frame_start = source.find(frame_text)
        if frame_start < 0:
            continue
        source_cursor = frame_start + len(frame_text)
        span_cursor = 0
        allow_italic_identifier = _frame_italic_ratio(frame) < 0.55
        for span in frame.spans:
            raw_value = span.text
            value = raw_value.strip()
            if not value:
                continue
            local_start = frame_text.find(raw_value, span_cursor)
            if local_start < 0:
                local_start = frame_text.find(value, span_cursor)
                if local_start < 0:
                    local_start = frame_text.find(value)
                value_start = local_start
                consumed_end = local_start + len(value)
            else:
                leading = len(raw_value) - len(raw_value.lstrip())
                value_start = local_start + leading
                consumed_end = local_start + len(raw_value)
            if local_start < 0:
                continue
            span_cursor = consumed_end
            if not _span_is_math(
                span,
                frame,
                allow_italic_identifier=allow_italic_identifier,
            ):
                continue
            ranges.append(
                MathRange(
                    frame_start + value_start,
                    frame_start + value_start + len(value),
                    "math-font-span",
                    85,
                )
            )
    return ranges


def classify_standalone_formula(
    frame: LayoutFrame, sensitivity: str = "balanced"
) -> tuple[bool, tuple[str, ...], int]:
    """Classify a text frame conservatively as a standalone display formula."""

    if sensitivity not in {"conservative", "balanced", "aggressive"}:
        raise ValueError(f"Unknown formula sensitivity: {sensitivity}")
    text = frame.text.strip()
    if not text or THEOREM_ENV_RE.search(text):
        return False, (), 0
    if re.search(r"\b(?:and|for|where|with)\s*$", text, re.IGNORECASE):
        return False, (), 0

    reasons: list[str] = []
    score = 0
    if LATEX_ENV_RE.search(text) or re.fullmatch(
        r"\s*(?:\$\$.*\$\$|\\\[.*\\\])\s*", text, re.DOTALL
    ):
        score += 6
        reasons.append("display-latex")

    visible_chars = sum(len(span.text.strip()) for span in frame.spans)
    allow_italic_identifier = (
        _frame_italic_ratio(frame) < 0.55 or len(_prose_words(text)) <= 1
    )
    math_font_chars = sum(
        (
            len(span.text.strip())
            if _span_uses_math_font(
                span,
                allow_italic_identifier=allow_italic_identifier,
            )
            else sum(_is_math_character(char) for char in span.text)
        )
        for span in frame.spans
        if span.text.strip()
    )
    math_font_ratio = math_font_chars / max(1, visible_chars)
    if math_font_ratio >= 0.55:
        score += 3
        reasons.append("math-font-majority")
    elif math_font_ratio >= 0.25:
        score += 1
        reasons.append("math-font-minority")

    expression_ranges = find_math_ranges(text, include_structure=False)
    expression_coverage = sum(item.end - item.start for item in expression_ranges) / max(
        1, len(text)
    )
    if expression_coverage >= 0.55:
        score += 2
        reasons.append("formula-coverage")
    elif expression_coverage >= 0.25:
        score += 1
        reasons.append("partial-formula-coverage")

    operator_count = sum(char in MATH_OPERATORS + "^_*/" for char in text)
    if operator_count >= 1:
        score += 2
        reasons.append("math-operator")
    if operator_count >= 3:
        score += 1

    character_ratio = _math_character_ratio(text)
    if character_ratio >= 0.20:
        score += 2
        reasons.append("math-symbol-density")
    elif character_ratio >= 0.08:
        score += 1
        reasons.append("math-symbols")

    if frame.alignment == "center":
        score += 1
        reasons.append("centered")
    if EQUATION_NUMBER_RE.search(text):
        score += 1
        reasons.append("equation-number")

    prose_words = _prose_words(text)
    if math_font_ratio >= 0.55 and not prose_words and frame.alignment == "center":
        score += 1
        reasons.append("compact-math-font")
    if len(prose_words) >= 8:
        score -= 4
        reasons.append("substantial-prose")
    elif len(prose_words) >= 4:
        score -= 2
        reasons.append("some-prose")

    threshold = {
        "conservative": 6,
        "balanced": 5,
        "aggressive": 4,
    }[sensitivity]
    return score >= threshold, tuple(reasons), score


def _vertical_overlap_ratio(
    first: tuple[float, float, float, float],
    second: tuple[float, float, float, float],
) -> float:
    overlap = max(0.0, min(first[3], second[3]) - max(first[1], second[1]))
    return overlap / max(0.1, min(first[3] - first[1], second[3] - second[1]))


def _horizontal_frame_gap(first: LayoutFrame, second: LayoutFrame) -> float:
    if first.bbox[2] < second.bbox[0]:
        return second.bbox[0] - first.bbox[2]
    if second.bbox[2] < first.bbox[0]:
        return first.bbox[0] - second.bbox[2]
    return 0.0


def _adjacent_formula_fragments(page_frames: list[LayoutFrame]) -> list[FormulaFrame]:
    preserved: list[FormulaFrame] = []
    formula_frames = [frame for frame in page_frames if frame.role == "formula"]
    if not formula_frames:
        return preserved
    changed = True
    while changed:
        changed = False
        for frame in page_frames:
            if frame.role == "formula" or _prose_words(frame.text):
                continue
            visible_spans = [span for span in frame.spans if span.text.strip()]
            if not visible_spans or not any(
                MATH_FONT_RE.search(span.font_name)
                or ITALIC_FONT_RE.search(span.font_name)
                for span in visible_spans
            ):
                continue
            neighbor = next(
                (
                    formula
                    for formula in formula_frames
                    if _vertical_overlap_ratio(frame.bbox, formula.bbox) >= 0.25
                    and _horizontal_frame_gap(frame, formula)
                    <= max(18.0, frame.font_size * 2)
                ),
                None,
            )
            if neighbor is None:
                continue
            frame.translatable = False
            frame.role = "formula"
            formula_frames.append(frame)
            preserved.append(
                FormulaFrame(
                    frame_id=frame.id,
                    page=frame.page,
                    bbox=frame.bbox,
                    source_text=frame.text,
                    reasons=("adjacent-display-fragment",),
                    score=5,
                )
            )
            changed = True
    return preserved


def _is_structural_extension_display(frame: LayoutFrame) -> bool:
    """Recognize multiline TeX displays that contain prose inside a delimiter."""

    visible_spans = [span for span in frame.spans if span.text.strip()]
    extension_spans = [
        span
        for span in visible_spans
        if _font_family(span.font_name) == "txex"
    ]
    extension_text = "".join(
        _normalize_tex_font_text(span.text, span.font_name)
        for span in extension_spans
    )
    if (
        not frame.translatable
        or frame.alignment != "center"
        or not extension_spans
        or not any(char in extension_text for char in "{}")
        or len(frame.text) > 180
        or not any(char in frame.text for char in "=≠≤≥:∑∫{}")
    ):
        return False
    baselines = {
        round(span.origin[1], 1)
        for span in visible_spans
        if _font_family(span.font_name) != "txex"
    }
    return (
        len(baselines) >= 2
        or frame.bbox[3] - frame.bbox[1] >= frame.font_size * 2.2
    )


def _is_connector_formula_fragment(
    frame: LayoutFrame,
    page_frames: list[LayoutFrame],
) -> bool:
    """Recognize short display fragments such as ``lambda_i x_i with``."""

    connector_words = {
        "and",
        "for",
        "if",
        "otherwise",
        "where",
        "with",
    }
    prose_words = [word.casefold() for word in _prose_words(frame.text)]
    if (
        not frame.translatable
        or frame.alignment != "center"
        or not prose_words
        or any(word not in connector_words for word in prose_words)
        or len(frame.text) > 100
    ):
        return False
    visible_spans = [span for span in frame.spans if span.text.strip()]
    if not any(
        MATH_FONT_RE.search(span.font_name)
        or ITALIC_FONT_RE.search(span.font_name)
        for span in visible_spans
        if span.text.strip().casefold() not in connector_words
    ):
        return False
    return any(
        formula.id != frame.id
        and formula.role == "formula"
        and _vertical_overlap_ratio(frame.bbox, formula.bbox) >= 0.25
        and _horizontal_frame_gap(frame, formula)
        <= max(36.0, frame.font_size * 4)
        for formula in page_frames
    )


def _is_compact_script_formula_fragment(
    frame: LayoutFrame,
    page_frames: list[LayoutFrame],
) -> bool:
    """Recognize split-off terms such as a trailing ``x_i`` in a display."""

    if (
        not frame.translatable
        or len(frame.text.strip()) > 24
        or len(_prose_words(frame.text)) > 1
    ):
        return False
    visible_spans = [span for span in frame.spans if span.text.strip()]
    if not visible_spans or not any(
        _script_position(span, frame) is not None for span in visible_spans
    ):
        return False
    if not all(
        MATH_FONT_RE.search(span.font_name)
        or ITALIC_FONT_RE.search(span.font_name)
        for span in visible_spans
    ):
        return False
    return any(
        formula.id != frame.id
        and formula.role == "formula"
        and _vertical_overlap_ratio(frame.bbox, formula.bbox) >= 0.25
        and _horizontal_frame_gap(frame, formula)
        <= max(18.0, frame.font_size * 2)
        for formula in page_frames
    )


def _protect_text(
    text: str,
    ranges: Iterable[MathRange],
    token_counter: int,
) -> tuple[str, tuple[MathToken, ...], int]:
    selected = _merge_adjacent_math_ranges(
        text, _select_non_overlapping_ranges(ranges)
    )
    assigned: list[tuple[MathRange, MathToken]] = []
    for item in selected:
        token = f"⟦M{token_counter:06d}⟧"
        token_counter += 1
        assigned.append(
            (
                item,
                MathToken(
                    token=token,
                    source=text[item.start : item.end],
                    kind=item.kind,
                ),
            )
        )

    protected = text
    for item, token in reversed(assigned):
        protected = protected[: item.start] + token.token + protected[item.end :]
    return protected, tuple(token for _, token in assigned), token_counter


def analyze_and_protect_layout(
    layout: LayoutDocument,
    sensitivity: str = "balanced",
) -> MathProtectionResult:
    """Return an independent math-aware layout and protected semantic units."""

    math_layout = copy.deepcopy(layout)
    standalone: list[FormulaFrame] = []
    for page in math_layout.pages:
        for frame in page.frames:
            is_formula, reasons, score = classify_standalone_formula(
                frame, sensitivity
            )
            if not is_formula:
                continue
            frame.translatable = False
            frame.role = "formula"
            standalone.append(
                FormulaFrame(
                    frame_id=frame.id,
                    page=frame.page,
                    bbox=frame.bbox,
                    source_text=frame.text,
                    reasons=reasons,
                    score=score,
                )
            )
        standalone.extend(_adjacent_formula_fragments(page.frames))

    font_normalization_count = normalize_tex_font_layout(math_layout)
    raw_units = build_semantic_units(math_layout)

    # Promote split display fragments only after semantic IDs are assigned.
    # This keeps existing translation caches stable when a missed formula is found.
    for page in math_layout.pages:
        for frame in page.frames:
            is_structural = _is_structural_extension_display(frame)
            is_connector = _is_connector_formula_fragment(
                frame, page.frames
            )
            is_compact_script = _is_compact_script_formula_fragment(
                frame, page.frames
            )
            if not (is_structural or is_connector or is_compact_script):
                continue
            frame.translatable = False
            frame.role = "formula"
            if is_structural:
                reason = "structural-extension-display"
            elif is_connector:
                reason = "connector-display-fragment"
            else:
                reason = "compact-script-display-fragment"
            standalone.append(
                FormulaFrame(
                    frame_id=frame.id,
                    page=frame.page,
                    bbox=frame.bbox,
                    source_text=frame.text,
                    reasons=(reason,),
                    score=6,
                )
            )

    normalized_frame_map = math_layout.frame_map()
    standalone = [
        dataclasses.replace(
            item,
            source_text=normalized_math_frame(
                normalized_frame_map[item.frame_id]
            ).text,
        )
        for item in standalone
    ]
    frame_map = math_layout.frame_map()
    protected_units: list[SemanticUnit] = []
    protections: dict[str, UnitMathProtection] = {}
    environments: list[TheoremEnvironment] = []
    token_counter = 0

    for unit in raw_units:
        source = unit.source_text
        ranges = find_math_ranges(source)
        ranges.extend(_span_ranges_for_unit(source, unit, frame_map))
        protected_source, tokens, token_counter = _protect_text(
            source, ranges, token_counter
        )
        protected_unit = dataclasses.replace(
            unit,
            source_text=protected_source,
            source_sha256=sha256_text(protected_source),
            word_count=count_words(protected_source),
            char_count=len(protected_source),
        )
        protected_units.append(protected_unit)
        protections[unit.id] = UnitMathProtection(
            unit_id=unit.id,
            pages=tuple(unit.pages),
            original_source=source,
            protected_source=protected_source,
            tokens=tokens,
        )

        theorem = THEOREM_ENV_RE.search(source)
        if theorem:
            environments.append(
                TheoremEnvironment(
                    unit_id=unit.id,
                    pages=tuple(unit.pages),
                    label=theorem.group("label").lower(),
                    number=theorem.group("number") or "",
                    source_preview=_normalize(source)[:240],
                )
            )

    return MathProtectionResult(
        layout=math_layout,
        units=protected_units,
        standalone_formulas=standalone,
        unit_protections=protections,
        theorem_environments=environments,
        sensitivity=sensitivity,
        font_normalization_count=font_normalization_count,
    )


def math_tokens_are_valid(
    text: str, protection: UnitMathProtection
) -> tuple[bool, str | None]:
    expected = [item.token for item in protection.tokens]
    present = MATH_TOKEN_RE.findall(text)
    expected_counts = Counter(expected)
    present_counts = Counter(present)
    if present_counts != expected_counts:
        missing = list((expected_counts - present_counts).elements())
        unexpected = list((present_counts - expected_counts).elements())
        details = []
        if missing:
            details.append("missing " + ", ".join(missing))
        if unexpected:
            details.append("unexpected or duplicated " + ", ".join(unexpected))
        return False, "; ".join(details) or "protected token mismatch"
    return True, None


def restore_math_tokens(text: str, protection: UnitMathProtection) -> str:
    valid, error = math_tokens_are_valid(text, protection)
    if not valid:
        raise ValueError(error or "Invalid math tokens")
    restored = text
    for item in protection.tokens:
        restored = restored.replace(item.token, item.source)
    if MATH_TOKEN_RE.search(restored):
        raise ValueError("Unrestored math placeholder remains in translated text")
    return restored


def protect_prepared_citation_math(prepared: Any) -> tuple[Any, int]:
    """Append math formulas to the existing citation P-token protection."""

    protected_source = str(prepared.protected_source)
    occupied = [
        (match.start(), match.end())
        for match in PROTECTED_CITATION_TOKEN_RE.finditer(protected_source)
    ]
    ranges = [
        item
        for item in find_math_ranges(protected_source)
        if not any(item.start < end and start < item.end for start, end in occupied)
    ]
    ranges = _select_non_overlapping_ranges(ranges)
    if not ranges:
        return prepared, 0

    tokens = dict(prepared.protected_tokens)
    next_index = 0
    if tokens:
        next_index = (
            max(int(token[2:6]) for token in tokens if token.startswith("⟦P"))
            + 1
        )
    replacements: list[tuple[MathRange, str]] = []
    for item in ranges:
        while f"⟦P{next_index:04d}⟧" in tokens:
            next_index += 1
        token = f"⟦P{next_index:04d}⟧"
        next_index += 1
        tokens[token] = protected_source[item.start : item.end]
        replacements.append((item, token))

    for item, token in reversed(replacements):
        protected_source = (
            protected_source[: item.start] + token + protected_source[item.end :]
        )
    return (
        dataclasses.replace(
            prepared,
            protected_source=protected_source,
            protected_tokens=tokens,
        ),
        len(replacements),
    )


def _compact_formula(text: str) -> str:
    return re.sub(r"\s+", "", text or "")


def _formula_ink_coverage(
    source_page: fitz.Page,
    output_page: fitz.Page,
    bbox: tuple[float, float, float, float],
) -> float | None:
    matrix = fitz.Matrix(2, 2)
    clip = fitz.Rect(bbox)
    source_pixmap = source_page.get_pixmap(
        matrix=matrix, clip=clip, colorspace=fitz.csGRAY, alpha=False
    )
    output_pixmap = output_page.get_pixmap(
        matrix=matrix, clip=clip, colorspace=fitz.csGRAY, alpha=False
    )
    if (
        source_pixmap.width != output_pixmap.width
        or source_pixmap.height != output_pixmap.height
    ):
        return 0.0
    source = np.frombuffer(source_pixmap.samples, dtype=np.uint8).reshape(
        source_pixmap.height, source_pixmap.width
    )
    output = np.frombuffer(output_pixmap.samples, dtype=np.uint8).reshape(
        output_pixmap.height, output_pixmap.width
    )
    source_ink = source < 190
    if int(source_ink.sum()) < 8:
        return None
    output_ink = output < 210
    expanded = output_ink.copy()
    # The replacement math font has slightly different bearings and stroke
    # placement. At 2x rendering, six pixels is about three PDF points.
    for y_shift in range(-6, 7):
        for x_shift in range(-6, 7):
            if y_shift == 0 and x_shift == 0:
                continue
            if (
                abs(y_shift) >= output_ink.shape[0]
                or abs(x_shift) >= output_ink.shape[1]
            ):
                continue
            y_source = slice(max(0, -y_shift), output_ink.shape[0] - max(0, y_shift))
            x_source = slice(max(0, -x_shift), output_ink.shape[1] - max(0, x_shift))
            y_target = slice(max(0, y_shift), output_ink.shape[0] - max(0, -y_shift))
            x_target = slice(max(0, x_shift), output_ink.shape[1] - max(0, -x_shift))
            expanded[y_target, x_target] |= output_ink[y_source, x_source]
    return float((source_ink & expanded).sum() / source_ink.sum())


def validate_math_output(
    input_pdf: Path,
    output_pdf: Path,
    result: MathProtectionResult,
    restored_translations: dict[str, str],
    layout_font: Path | None,
    fallback_fonts: Iterable[Path] = (),
    restored_formula_frames: Iterable[str] = (),
) -> dict[str, Any]:
    standalone_mismatches: list[dict[str, Any]] = []
    standalone_font_substitution_warnings: list[dict[str, Any]] = []
    inline_mismatches: list[dict[str, Any]] = []
    inline_text_layer_unverifiable: list[dict[str, Any]] = []
    fallback_fonts = list(fallback_fonts)
    restored_formula_frames = set(restored_formula_frames)
    formula_frame_ids = {
        item.frame_id for item in result.standalone_formulas
    }
    formula_only_unit_ids = {
        unit.id
        for unit in result.units
        if unit.frame_ids
        and all(frame_id in formula_frame_ids for frame_id in unit.frame_ids)
    }
    checked_protections = {
        unit_id: protection
        for unit_id, protection in result.unit_protections.items()
        if unit_id not in formula_only_unit_ids
    }

    with fitz.open(input_pdf) as input_document, fitz.open(
        output_pdf
    ) as output_document:
        for item in result.standalone_formulas:
            source_page = input_document[item.page - 1]
            page = output_document[item.page - 1]
            coverage = _formula_ink_coverage(source_page, page, item.bbox)
            if coverage is not None and coverage < 0.78:
                if item.frame_id in restored_formula_frames:
                    continue
                issue = {
                    "frame_id": item.frame_id,
                    "page": item.page,
                    "expected": item.source_text,
                    "source_ink_coverage": round(coverage, 4),
                }
                standalone_mismatches.append(issue)

        page_text = {
            page_number: _compact_formula(output_document[page_number - 1].get_text())
            for page_number in {
                page
                for protection in checked_protections.values()
                if protection.tokens
                for page in protection.pages
            }
        }
        for unit_id, protection in checked_protections.items():
            if not protection.tokens:
                continue
            translated = restored_translations.get(unit_id, "")
            for token in protection.tokens:
                if token.source not in translated:
                    inline_mismatches.append(
                        {
                            "unit_id": unit_id,
                            "pages": list(protection.pages),
                            "token": token.token,
                            "formula": token.source,
                            "reason": "formula missing after restoration",
                        }
                    )
                    continue
                expected = _compact_formula(token.source)
                if not expected or len(expected) > 180:
                    continue
                if not any(expected in page_text.get(page, "") for page in protection.pages):
                    issue = {
                        "unit_id": unit_id,
                        "pages": list(protection.pages),
                        "token": token.token,
                        "formula": token.source,
                        "reason": "formula not found in output PDF text layer",
                    }
                    if any(
                        char in UNICODE_SCRIPT_CHARS
                        or 0x1D400 <= ord(char) <= 0x1D7FF
                        for char in expected
                    ):
                        inline_text_layer_unverifiable.append(issue)
                    else:
                        inline_mismatches.append(issue)

    missing_glyphs = missing_math_glyphs(
        layout_font,
        (
            token.source
            for protection in checked_protections.values()
            for token in protection.tokens
        ),
        fallback_fonts=fallback_fonts,
    )
    inline_formula_checks = sum(
        len(protection.tokens) for protection in checked_protections.values()
    )
    checks_passed = not standalone_mismatches and not inline_mismatches
    return {
        "checks_passed": checks_passed,
        "standalone_formula_checks": len(result.standalone_formulas),
        "standalone_formula_mismatches": standalone_mismatches,
        "standalone_font_substitution_warnings": (
            standalone_font_substitution_warnings
        ),
        "inline_formula_checks": inline_formula_checks,
        "inline_formula_mismatches": inline_mismatches,
        "inline_text_layer_unverifiable": inline_text_layer_unverifiable,
        "layout_font": str(layout_font) if layout_font else None,
        "fallback_fonts": [str(path) for path in fallback_fonts],
        "missing_math_glyphs": missing_glyphs,
    }


def missing_math_glyphs(
    font_path: Path | None,
    formula_values: Iterable[str],
    *,
    fallback_fonts: Iterable[Path] = (),
) -> list[dict[str, str]]:
    font_paths = [
        path
        for path in [font_path, *fallback_fonts]
        if path is not None and path.exists()
    ]
    if not font_paths:
        return []
    fonts = []
    for path in font_paths:
        try:
            fonts.append(fitz.Font(fontfile=str(path)))
        except Exception:
            continue
    if not fonts:
        return []

    characters = {
        char
        for value in formula_values
        for char in value
        if not char.isspace()
        and char not in UNICODE_SCRIPT_CHARS
        and (_is_math_character(char) or ord(char) > 127)
    }
    missing = []
    for char in sorted(characters, key=ord):
        try:
            supported = any(font.has_glyph(ord(char)) for font in fonts)
        except Exception:
            supported = True
        if not supported:
            missing.append(
                {
                    "character": char,
                    "codepoint": f"U+{ord(char):04X}",
                    "name": unicodedata.name(char, "UNKNOWN"),
                }
            )
    return missing
