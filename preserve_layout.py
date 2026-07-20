#!/usr/bin/env python3
"""Fixed-layout extraction, semantic grouping, composition, and QA for PDF translation."""

from __future__ import annotations

import dataclasses
import hashlib
import html
import json
import math
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

try:
    import pymupdf as fitz
except ImportError:  # PyMuPDF versions before 1.24 use the old import name.
    try:
        import fitz  # type: ignore[no-redef]
    except ImportError as exc:  # pragma: no cover - depends on local env
        raise RuntimeError("PyMuPDF is required; run: .venv/bin/pip install -r requirements.txt") from exc


LAYOUT_SCHEMA_VERSION = 4
PAGE_NUMBER_RE = re.compile(r"^(?:[-\s]*)?(?:\d{1,4}|[ivxlcdmIVXLCDM]{1,12})(?:[-\s]*)?$")
WORD_RE = re.compile(r"[A-Za-z]+(?:['-][A-Za-z]+)?")
HEADING_RE = re.compile(
    r"^(?:chapter|part|book|section|appendix|contents|references|bibliography)\b",
    re.IGNORECASE,
)
SENTENCE_END_RE = re.compile(r"[.!?。！？][\"'’”»\])}]*$")
WHITESPACE_RE = re.compile(r"\s+")
TOC_LINE_PAGE_RE = re.compile(r"(?:^|\s)(\d{1,4}|[ivxlcdmIVXLCDM]{1,12})\s*$")
REFERENCE_HEADING_RE = re.compile(
    r"^(?:selected\s+)?(?:bibliography|references)(?::|\b)", re.IGNORECASE
)
INDEX_HEADING_RE = re.compile(
    r"^(?:(?:\d{1,4}\s+)?index|index(?:\s+\d{1,4})?)$", re.IGNORECASE
)
REFERENCE_ENTRY_RE = re.compile(r"^\s*[-*•]\s+")
FOOTNOTE_START_RE = re.compile(r"^\s*(\d{1,3})\s+")
URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
CJK_FONT_CANDIDATES = [
    Path("/System/Library/Fonts/Hiragino Sans GB.ttc"),
    Path("/System/Library/Fonts/STHeiti Medium.ttc"),
    Path("/System/Library/Fonts/STHeiti Light.ttc"),
    Path("/Library/Fonts/Arial Unicode.ttf"),
    Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
    Path("/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc"),
    Path("/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc"),
    Path("/usr/share/fonts/opentype/adobe-source-han-sans/SourceHanSansSC-Regular.otf"),
]


class LayoutError(RuntimeError):
    pass


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def count_words(text: str) -> int:
    return len(WORD_RE.findall(text))


def estimate_tokens(text: str) -> int:
    return max(1, int(math.ceil(len(text) * 0.3)))


@dataclasses.dataclass
class LayoutSpan:
    text: str
    bbox: tuple[float, float, float, float]
    origin: tuple[float, float]
    font_name: str
    font_size: float
    color: int
    flags: int

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "LayoutSpan":
        value = dict(value)
        value["bbox"] = tuple(float(item) for item in value["bbox"])
        value["origin"] = tuple(float(item) for item in value.get("origin", (0, 0)))
        return cls(**value)


@dataclasses.dataclass
class LayoutFrame:
    id: str
    page: int
    bbox: tuple[float, float, float, float]
    text: str
    lines: list[str]
    line_bboxes: list[tuple[float, float, float, float]]
    font_name: str
    font_size: float
    color: int
    flags: int
    alignment: str
    rotation: int
    role: str
    translatable: bool
    image_overlap: float
    spans: list[LayoutSpan] = dataclasses.field(default_factory=list)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "LayoutFrame":
        value = dict(value)
        value["bbox"] = tuple(float(item) for item in value["bbox"])
        value["line_bboxes"] = [
            tuple(float(item) for item in bbox) for bbox in value.get("line_bboxes", [])
        ]
        value["spans"] = [LayoutSpan.from_dict(item) for item in value.get("spans", [])]
        return cls(**value)


@dataclasses.dataclass
class LayoutPage:
    number: int
    width: float
    height: float
    rotation: int
    frames: list[LayoutFrame]
    image_rects: list[tuple[float, float, float, float]]
    link_count: int

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "LayoutPage":
        value = dict(value)
        value["frames"] = [LayoutFrame.from_dict(item) for item in value["frames"]]
        value["image_rects"] = [tuple(float(x) for x in item) for item in value["image_rects"]]
        return cls(**value)


@dataclasses.dataclass
class LayoutDocument:
    schema_version: int
    input_pdf: str
    page_count: int
    pages: list[LayoutPage]
    metadata: dict[str, Any]
    toc_count: int

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "LayoutDocument":
        value = dict(value)
        value["pages"] = [LayoutPage.from_dict(item) for item in value["pages"]]
        return cls(**value)

    def frame_map(self) -> dict[str, LayoutFrame]:
        return {frame.id: frame for page in self.pages for frame in page.frames}


@dataclasses.dataclass
class SemanticUnit:
    id: str
    frame_ids: list[str]
    pages: list[int]
    source_text: str
    source_sha256: str
    word_count: int
    char_count: int
    crosses_page: bool

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "SemanticUnit":
        return cls(**value)


@dataclasses.dataclass
class TranslationBatch:
    index: int
    unit_ids: list[str]
    word_count: int
    char_count: int


@dataclasses.dataclass
class CitationGroup:
    id: str
    role: str
    page: int
    frame_ids: list[str]
    member_unit_ids: list[str]
    source_text: str
    source_sha256: str
    word_count: int
    char_count: int


def _normalize_text(text: str) -> str:
    return WHITESPACE_RE.sub(" ", text).strip()


def _join_lines(lines: Iterable[str]) -> str:
    result = ""
    for raw_line in lines:
        line = _normalize_text(raw_line)
        if not line:
            continue
        if not result:
            result = line
        elif result.endswith("-") and not result.endswith(" -") and line[:1].islower():
            result = result[:-1] + line
        elif re.match(r"^[-*•]\s+", line):
            result += "\n" + line
        else:
            result += " " + line
    return result.strip()


def _rect_area(rect: tuple[float, float, float, float]) -> float:
    x0, y0, x1, y1 = rect
    return max(0.0, x1 - x0) * max(0.0, y1 - y0)


def _intersection_ratio(
    rect: tuple[float, float, float, float],
    other: tuple[float, float, float, float],
) -> float:
    x0 = max(rect[0], other[0])
    y0 = max(rect[1], other[1])
    x1 = min(rect[2], other[2])
    y1 = min(rect[3], other[3])
    intersection = _rect_area((x0, y0, x1, y1))
    return intersection / max(1.0, _rect_area(rect))


def _dedupe_rects(rects: Iterable[fitz.Rect]) -> list[tuple[float, float, float, float]]:
    seen: set[tuple[float, float, float, float]] = set()
    result: list[tuple[float, float, float, float]] = []
    for rect in rects:
        item = tuple(round(float(value), 3) for value in (rect.x0, rect.y0, rect.x1, rect.y1))
        if item not in seen and _rect_area(item) > 0:
            seen.add(item)
            result.append(item)
    return sorted(result)


def _page_image_rects(page: fitz.Page) -> list[tuple[float, float, float, float]]:
    rects: list[fitz.Rect] = []
    for image in page.get_images(full=True):
        try:
            rects.extend(page.get_image_rects(image[0]))
        except (RuntimeError, ValueError):
            continue
    return _dedupe_rects(rects)


def _alignment_for_block(
    bbox: tuple[float, float, float, float],
    line_bboxes: list[tuple[float, float, float, float]],
    page_width: float,
) -> str:
    x0, _, x1, _ = bbox
    width = max(1.0, x1 - x0)
    center_delta = abs(((x0 + x1) / 2) - (page_width / 2))
    if width < page_width * 0.8 and center_delta < page_width * 0.04:
        return "center"
    if len(line_bboxes) >= 3:
        full_lines = sum(1 for line in line_bboxes[:-1] if (line[2] - line[0]) >= width * 0.92)
        if full_lines >= max(1, len(line_bboxes[:-1]) - 1):
            return "justify"
    if x0 > page_width * 0.5 and x1 > page_width * 0.88:
        return "right"
    return "left"


def _rotation_from_direction(direction: Any) -> int:
    try:
        dx, dy = float(direction[0]), float(direction[1])
    except (TypeError, ValueError, IndexError):
        return 0
    if abs(dx - 1) < 0.15 and abs(dy) < 0.15:
        return 0
    if abs(dx) < 0.15 and abs(dy + 1) < 0.15:
        return 90
    if abs(dx + 1) < 0.15 and abs(dy) < 0.15:
        return 180
    if abs(dx) < 0.15 and abs(dy - 1) < 0.15:
        return 270
    return 0


def _classify_role(
    text: str,
    bbox: tuple[float, float, float, float],
    page_height: float,
    font_size: float,
    median_font_size: float,
) -> str:
    if PAGE_NUMBER_RE.match(text) and (bbox[1] < page_height * 0.12 or bbox[3] > page_height * 0.86):
        return "page_number"
    if bbox[3] < page_height * 0.09:
        return "header"
    if bbox[1] > page_height * 0.92:
        return "footer"
    if HEADING_RE.match(text) or (
        font_size >= max(12.0, median_font_size * 1.28) and len(text) <= 180
    ):
        return "heading"
    return "body"


def _near_image(
    bbox: tuple[float, float, float, float],
    image_rects: list[tuple[float, float, float, float]],
    tolerance: float,
) -> bool:
    for image in image_rects:
        horizontal_overlap = max(0.0, min(bbox[2], image[2]) - max(bbox[0], image[0]))
        minimum_width = max(1.0, min(bbox[2] - bbox[0], image[2] - image[0]))
        if horizontal_overlap / minimum_width < 0.25:
            continue
        vertical_gap = max(0.0, max(image[1] - bbox[3], bbox[1] - image[3]))
        if vertical_gap <= tolerance:
            return True
    return False


def _refine_page_roles(
    frames: list[LayoutFrame],
    page_height: float,
    median_font_size: float,
    image_rects: list[tuple[float, float, float, float]],
    reference_section_active: bool,
) -> bool:
    def is_reference_section_heading(frame: LayoutFrame) -> bool:
        text = frame.text.strip()
        return bool(
            REFERENCE_HEADING_RE.match(text)
            and len(text) <= 180
            and not TOC_LINE_PAGE_RE.search(text)
            and "..." not in text
        )

    has_reference_heading = any(is_reference_section_heading(frame) for frame in frames)
    reference_section_active = reference_section_active or has_reference_heading
    footnote_started = False
    for frame in sorted(frames, key=lambda item: (item.bbox[1], item.bbox[0])):
        if is_reference_section_heading(frame):
            frame.role = "heading"
            continue
        if frame.role != "body":
            continue
        if reference_section_active:
            frame.role = "reference"
            continue
        small_bottom_text = frame.bbox[1] >= page_height * 0.56 and (
            frame.font_size <= median_font_size * 0.86
            or bool(citation_markers(frame))
        )
        if small_bottom_text and (FOOTNOTE_START_RE.match(frame.text) or footnote_started):
            frame.role = "footnote"
            footnote_started = True
            continue
        if (
            len(frame.text) <= 360
            and frame.font_size <= median_font_size * 0.98
            and _near_image(frame.bbox, image_rects, max(12.0, frame.font_size * 3.0))
        ):
            frame.role = "caption"
    return reference_section_active


def citation_markers(frame: LayoutFrame) -> list[str]:
    markers: list[str] = []
    for span in frame.spans:
        marker = span.text.strip()
        if not re.fullmatch(r"\d{1,3}", marker):
            continue
        if span.font_size > frame.font_size * 0.82:
            continue
        same_line = [
            candidate
            for candidate in frame.spans
            if candidate is not span
            and candidate.font_size >= frame.font_size * 0.88
            and min(candidate.bbox[3], span.bbox[3])
            > max(candidate.bbox[1], span.bbox[1])
        ]
        if not same_line:
            continue
        normal_baseline = max(candidate.origin[1] for candidate in same_line)
        if span.origin[1] > normal_baseline - max(1.0, frame.font_size * 0.14):
            continue
        if marker not in markers:
            markers.append(marker)
    return markers


def extract_layout(pdf_path: Path) -> LayoutDocument:
    pages: list[LayoutPage] = []
    reference_section_active = False
    with fitz.open(pdf_path) as document:
        for page_index, page in enumerate(document):
            page_number = page_index + 1
            page_dict = page.get_text("dict", sort=True)
            image_rects = _page_image_rects(page)
            raw_blocks: list[dict[str, Any]] = [
                block for block in page_dict.get("blocks", []) if block.get("type") == 0
            ]
            all_sizes = [
                float(span.get("size") or 0)
                for block in raw_blocks
                for line in block.get("lines", [])
                for span in line.get("spans", [])
                if (span.get("text") or "").strip() and float(span.get("size") or 0) > 0
            ]
            median_size = float(np.median(all_sizes)) if all_sizes else 10.0
            frames: list[LayoutFrame] = []

            for block in raw_blocks:
                lines: list[str] = []
                line_bboxes: list[tuple[float, float, float, float]] = []
                spans: list[dict[str, Any]] = []
                for line in block.get("lines", []):
                    line_spans = [span for span in line.get("spans", []) if (span.get("text") or "")]
                    line_text = "".join(str(span.get("text") or "") for span in line_spans)
                    if line_text.strip():
                        lines.append(line_text)
                        line_bboxes.append(tuple(float(value) for value in line.get("bbox", block["bbox"])))
                        spans.extend(line_spans)
                text = _join_lines(lines)
                if not text or not spans:
                    continue

                bbox = tuple(float(value) for value in block["bbox"])
                dominant = max(spans, key=lambda span: len(str(span.get("text") or "").strip()))
                font_size = float(dominant.get("size") or median_size)
                overlap = max((_intersection_ratio(bbox, image) for image in image_rects), default=0.0)
                role = _classify_role(text, bbox, page.rect.height, font_size, median_size)
                translatable = role != "page_number" and bool(re.search(r"[A-Za-z]", text))
                direction = block.get("lines", [{}])[0].get("dir", (1, 0)) if block.get("lines") else (1, 0)
                frames.append(
                    LayoutFrame(
                        id=f"p{page_number:04d}-b{len(frames) + 1:03d}",
                        page=page_number,
                        bbox=bbox,
                        text=text,
                        lines=[_normalize_text(line) for line in lines if _normalize_text(line)],
                        line_bboxes=line_bboxes,
                        font_name=str(dominant.get("font") or ""),
                        font_size=round(font_size, 3),
                        color=int(dominant.get("color") or 0),
                        flags=int(dominant.get("flags") or 0),
                        alignment=_alignment_for_block(bbox, line_bboxes, page.rect.width),
                        rotation=_rotation_from_direction(direction),
                        role=role,
                        translatable=translatable,
                        image_overlap=round(overlap, 4),
                        spans=[
                            LayoutSpan(
                                text=str(span.get("text") or ""),
                                bbox=tuple(
                                    float(value)
                                    for value in span.get("bbox", block["bbox"])
                                ),
                                origin=tuple(
                                    float(value) for value in span.get("origin", (0, 0))
                                ),
                                font_name=str(span.get("font") or ""),
                                font_size=round(float(span.get("size") or median_size), 3),
                                color=int(span.get("color") or 0),
                                flags=int(span.get("flags") or 0),
                            )
                            for span in spans
                        ],
                    )
                )

            reference_section_active = _refine_page_roles(
                frames,
                float(page.rect.height),
                median_size,
                image_rects,
                reference_section_active,
            )

            pages.append(
                LayoutPage(
                    number=page_number,
                    width=round(float(page.rect.width), 3),
                    height=round(float(page.rect.height), 3),
                    rotation=int(page.rotation),
                    frames=frames,
                    image_rects=image_rects,
                    link_count=len(page.get_links()),
                )
            )

        extracted_chars = sum(
            len(frame.text) for item in pages for frame in item.frames if frame.translatable
        )
        if extracted_chars < max(80, len(pages) * 20):
            raise LayoutError(
                "Very little translatable text was extracted. Run OCR before preserve-layout translation."
            )
        metadata = {key: value for key, value in document.metadata.items() if value is not None}
        toc_count = len(document.get_toc(simple=False))

    return LayoutDocument(
        schema_version=LAYOUT_SCHEMA_VERSION,
        input_pdf=str(pdf_path),
        page_count=len(pages),
        pages=pages,
        metadata=metadata,
        toc_count=toc_count,
    )


def _body_frames(page: LayoutPage) -> list[LayoutFrame]:
    return [
        frame
        for frame in page.frames
        if frame.translatable
        and frame.role in {"body", "footnote", "reference", "caption"}
        and frame.image_overlap < 0.2
    ]


def _continues_on_next_page(
    previous: LayoutFrame,
    following: LayoutFrame,
    previous_page: LayoutPage,
    following_page: LayoutPage,
) -> bool:
    previous_text = previous.text.rstrip()
    following_text = following.text.lstrip()
    if not previous_text or not following_text:
        return False
    if HEADING_RE.match(following_text) or following.role == "heading":
        return False
    if SENTENCE_END_RE.search(previous_text):
        return False
    if previous.bbox[3] < previous_page.height * 0.6:
        return False
    if following.bbox[1] > following_page.height * 0.45:
        return False
    if abs(previous.font_size - following.font_size) > max(1.5, previous.font_size * 0.22):
        return False
    x_tolerance = max(18.0, previous_page.width * 0.05)
    if abs(previous.bbox[0] - following.bbox[0]) > x_tolerance:
        return False
    previous_width = previous.bbox[2] - previous.bbox[0]
    following_width = following.bbox[2] - following.bbox[0]
    if min(previous_width, following_width) / max(1.0, max(previous_width, following_width)) < 0.58:
        return False
    strong_continuation = previous_text.endswith(("-", ",", ";", ":", "—", "–"))
    starts_lower = following_text[:1].islower()
    return strong_continuation or starts_lower or not SENTENCE_END_RE.search(previous_text)


def _join_frame_texts(frames: list[LayoutFrame]) -> str:
    result = ""
    for frame in frames:
        text = frame.text.strip()
        if not result:
            result = text
        elif result.endswith("-") and not result.endswith(" -") and text[:1].islower():
            result = result[:-1] + text
        else:
            result += " " + text
    return _normalize_text(result)


def build_semantic_units(layout: LayoutDocument) -> list[SemanticUnit]:
    frame_map = layout.frame_map()
    ordered_frames = [
        frame for page in layout.pages for frame in page.frames if frame.translatable
    ]
    parent = {frame.id: frame.id for frame in ordered_frames}

    def find(frame_id: str) -> str:
        while parent[frame_id] != frame_id:
            parent[frame_id] = parent[parent[frame_id]]
            frame_id = parent[frame_id]
        return frame_id

    def union(left: str, right: str) -> None:
        left_root = find(left)
        right_root = find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    for previous_page, following_page in zip(layout.pages, layout.pages[1:]):
        previous_frames = _body_frames(previous_page)
        following_frames = _body_frames(following_page)
        if not previous_frames or not following_frames:
            continue
        previous = previous_frames[-1]
        following = following_frames[0]
        if _continues_on_next_page(previous, following, previous_page, following_page):
            union(previous.id, following.id)

    groups: dict[str, list[LayoutFrame]] = {}
    for frame in ordered_frames:
        groups.setdefault(find(frame.id), []).append(frame_map[frame.id])

    units: list[SemanticUnit] = []
    seen_roots: set[str] = set()
    for frame in ordered_frames:
        root = find(frame.id)
        if root in seen_roots:
            continue
        seen_roots.add(root)
        frames = groups[root]
        source = _join_frame_texts(frames)
        pages = list(dict.fromkeys(item.page for item in frames))
        units.append(
            SemanticUnit(
                id=f"u{len(units) + 1:05d}",
                frame_ids=[item.id for item in frames],
                pages=pages,
                source_text=source,
                source_sha256=sha256_text(source),
                word_count=count_words(source),
                char_count=len(source),
                crosses_page=len(pages) > 1,
            )
        )
    return units


def build_citation_groups(
    layout: LayoutDocument, units: list[SemanticUnit]
) -> list[CitationGroup]:
    unit_for_frame = {
        frame_id: unit.id for unit in units for frame_id in unit.frame_ids
    }
    groups: list[CitationGroup] = []
    index_section_active = False
    for page in layout.pages:
        if any(
            INDEX_HEADING_RE.match(WHITESPACE_RE.sub(" ", frame.text).strip())
            for frame in page.frames
        ):
            index_section_active = True
        if index_section_active:
            continue
        for role in ("footnote", "reference"):
            frames = [
                frame
                for frame in page.frames
                if frame.translatable and frame.role == role
            ]
            if not frames:
                continue
            frames.sort(key=lambda item: (item.bbox[1], item.bbox[0]))
            source = "\n".join(frame.text.strip() for frame in frames if frame.text.strip())
            member_unit_ids = list(
                dict.fromkeys(
                    unit_for_frame[frame.id]
                    for frame in frames
                    if frame.id in unit_for_frame
                )
            )
            groups.append(
                CitationGroup(
                    id=f"c{page.number:04d}-{role}",
                    role=role,
                    page=page.number,
                    frame_ids=[frame.id for frame in frames],
                    member_unit_ids=member_unit_ids,
                    source_text=source,
                    source_sha256=sha256_text(source),
                    word_count=count_words(source),
                    char_count=len(source),
                )
            )
    return groups


def build_translation_batches(
    units: list[SemanticUnit], max_words: int, max_chars: int
) -> list[TranslationBatch]:
    batches: list[TranslationBatch] = []
    current: list[SemanticUnit] = []
    words = 0
    chars = 0

    def emit() -> None:
        nonlocal current, words, chars
        if not current:
            return
        batches.append(
            TranslationBatch(
                index=len(batches) + 1,
                unit_ids=[unit.id for unit in current],
                word_count=words,
                char_count=chars,
            )
        )
        current = []
        words = 0
        chars = 0

    for unit in units:
        if current and (words + unit.word_count > max_words or chars + unit.char_count > max_chars):
            emit()
        current.append(unit)
        words += unit.word_count
        chars += unit.char_count
    emit()
    return batches


def select_context_before(
    units: list[SemanticUnit], start_index: int, translations: dict[str, str], token_budget: int
) -> list[dict[str, str]]:
    selected: list[dict[str, str]] = []
    used = 0
    for unit in reversed(units[:start_index]):
        translated = translations.get(unit.id, "")
        item_tokens = estimate_tokens(unit.source_text + translated)
        if selected and used + item_tokens > token_budget:
            break
        selected.append({"id": unit.id, "source": unit.source_text, "translation": translated})
        used += item_tokens
    selected.reverse()
    return selected


def select_context_after(
    units: list[SemanticUnit], end_index: int, token_budget: int
) -> list[dict[str, str]]:
    selected: list[dict[str, str]] = []
    used = 0
    for unit in units[end_index:]:
        item_tokens = estimate_tokens(unit.source_text)
        if selected and used + item_tokens > token_budget:
            break
        selected.append({"id": unit.id, "source": unit.source_text})
        used += item_tokens
    return selected


def save_layout_artifacts(
    out_dir: Path,
    layout: LayoutDocument,
    units: list[SemanticUnit],
    batches: list[TranslationBatch],
) -> None:
    layout_dir = out_dir / "layout"
    pages_dir = layout_dir / "pages"
    batch_dir = layout_dir / "batches" / "source"
    translation_dir = layout_dir / "translations"
    pages_dir.mkdir(parents=True, exist_ok=True)
    batch_dir.mkdir(parents=True, exist_ok=True)
    translation_dir.mkdir(parents=True, exist_ok=True)

    summary = dataclasses.asdict(layout)
    summary["pages"] = [
        {
            "number": page.number,
            "width": page.width,
            "height": page.height,
            "rotation": page.rotation,
            "frame_count": len(page.frames),
            "image_rects": page.image_rects,
            "link_count": page.link_count,
        }
        for page in layout.pages
    ]
    (layout_dir / "document.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    for page in layout.pages:
        (pages_dir / f"{page.number:04d}.json").write_text(
            json.dumps(dataclasses.asdict(page), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    (layout_dir / "units.json").write_text(
        json.dumps([dataclasses.asdict(unit) for unit in units], ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    unit_map = {unit.id: unit for unit in units}
    for batch in batches:
        payload = dataclasses.asdict(batch)
        payload["units"] = [dataclasses.asdict(unit_map[unit_id]) for unit_id in batch.unit_ids]
        (batch_dir / f"{batch.index:04d}.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )


def save_citation_artifacts(out_dir: Path, groups: list[CitationGroup]) -> None:
    citation_dir = out_dir / "layout" / "citations"
    (citation_dir / "translations").mkdir(parents=True, exist_ok=True)
    (citation_dir / "groups.json").write_text(
        json.dumps(
            [dataclasses.asdict(group) for group in groups],
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def source_markdown(layout: LayoutDocument) -> str:
    parts: list[str] = []
    for page in layout.pages:
        translatable = [frame.text for frame in page.frames if frame.translatable]
        if translatable:
            parts.append(f"<!-- page {page.number} -->")
            parts.extend(translatable)
    return "\n\n".join(parts).strip() + "\n"


def translated_markdown(units: list[SemanticUnit], translations: dict[str, str]) -> str:
    parts: list[str] = []
    for unit in units:
        pages = ",".join(str(page) for page in unit.pages)
        parts.append(f"<!-- unit {unit.id}; pages {pages} -->")
        parts.append(translations[unit.id].strip())
    return "\n\n".join(parts).strip() + "\n"


def _rgb_from_pdf_color(color: int) -> tuple[float, float, float]:
    color = int(color) & 0xFFFFFF
    return (
        ((color >> 16) & 255) / 255.0,
        ((color >> 8) & 255) / 255.0,
        (color & 255) / 255.0,
    )


def resolve_cjk_font(font_path: Path | None) -> Path:
    if font_path:
        if not font_path.exists():
            raise LayoutError(f"Layout font not found: {font_path}")
        return font_path
    for candidate in CJK_FONT_CANDIDATES:
        if candidate.exists():
            return candidate
    raise LayoutError(
        "No embeddable Chinese font was found. Pass --layout-font with a CJK TTF, OTF, or TTC file."
    )


def pre_subset_layout_font(
    font_path: Path | None,
    output_dir: Path,
    text_values: Iterable[str],
) -> tuple[Path, dict[str, Any]]:
    """Build a bounded render font without touching fonts embedded in the source PDF."""

    characters = {
        char
        for value in text_values
        for char in value
        if not char.isspace() and ord(char) >= 32 and char != "\ufffd"
    }
    characters.update(
        "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
        " .,;:!?()[]{}+-=<>/\\'\""
    )
    font_dir = output_dir / "layout" / "fonts"
    font_dir.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    font = None
    source_font = resolve_cjk_font(font_path)
    font_selection: dict[str, Any] = {"method": "explicit-or-default"}
    try:
        from fontTools import subset as font_subset
        from fontTools.ttLib import TTFont

        if font_path is None:
            scored_candidates: list[tuple[int, int, Path]] = []
            for candidate_index, candidate in enumerate(CJK_FONT_CANDIDATES):
                if not candidate.exists():
                    continue
                candidate_font = None
                try:
                    font_kwargs = (
                        {"fontNumber": 0}
                        if candidate.suffix.lower() in {".ttc", ".otc"}
                        else {}
                    )
                    candidate_font = TTFont(
                        str(candidate), lazy=True, **font_kwargs
                    )
                    candidate_cmap = candidate_font.getBestCmap() or {}
                    scored_candidates.append(
                        (
                            sum(
                                1
                                for char in characters
                                if ord(char) not in candidate_cmap
                            ),
                            candidate_index,
                            candidate,
                        )
                    )
                except Exception:
                    continue
                finally:
                    if candidate_font is not None:
                        candidate_font.close()
            if scored_candidates:
                missing_count, _, source_font = min(scored_candidates)
                font_selection = {
                    "method": "best-character-coverage",
                    "candidate_count": len(scored_candidates),
                    "missing_character_count": missing_count,
                }

        options = font_subset.Options()
        options.layout_features = "*"
        options.name_IDs = ["*"]
        options.name_legacy = True
        options.name_languages = ["*"]
        options.drop_tables += ["feat", "meta", "morx"]
        if source_font.suffix.lower() in {".ttc", ".otc"}:
            options.font_number = 0
        font = font_subset.load_font(str(source_font), options)
        cmap = font.getBestCmap() or {}
        missing_characters = sorted(
            ord(char) for char in characters if ord(char) not in cmap
        )
        suffix = ".otf" if font.sfntVersion == "OTTO" else ".ttf"
        subset_path = font_dir / f"layout-cjk.subset{suffix}"
        temporary_path = subset_path.with_name(f".{subset_path.name}.tmp")
        if temporary_path.exists():
            temporary_path.unlink()
        subsetter = font_subset.Subsetter(options=options)
        subsetter.populate(unicodes={ord(char) for char in characters})
        subsetter.subset(font)
        font_subset.save_font(font, str(temporary_path), options)
        with TTFont(str(temporary_path), lazy=True) as validation_font:
            if not validation_font.getBestCmap():
                raise LayoutError("The generated layout font has no Unicode character map.")
            if "post" not in validation_font:
                raise LayoutError("The generated layout font has no 'post' table.")
        os.replace(temporary_path, subset_path)
    except Exception as exc:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()
        return source_font, {
            "enabled": False,
            "reason": f"{type(exc).__name__}: {exc}",
            "source_font": str(source_font),
            "source_size_bytes": source_font.stat().st_size,
            "requested_character_count": len(characters),
            "selection": font_selection,
        }
    finally:
        if font is not None:
            font.close()
    return subset_path, {
        "enabled": True,
        "method": "fonttools-pre-subset",
        "source_font": str(source_font),
        "render_font": str(subset_path),
        "requested_character_count": len(characters),
        "missing_character_count": len(missing_characters),
        "missing_characters": [
            f"U+{codepoint:04X}" for codepoint in missing_characters
        ],
        "selection": font_selection,
        "source_size_bytes": source_font.stat().st_size,
        "render_size_bytes": subset_path.stat().st_size,
    }


def _fitz_alignment(name: str, role: str = "body") -> int:
    if role in {"heading", "header", "footer", "caption"}:
        if name == "center":
            return fitz.TEXT_ALIGN_CENTER
        if name == "right":
            return fitz.TEXT_ALIGN_RIGHT
        if name == "justify":
            return fitz.TEXT_ALIGN_JUSTIFY
    return fitz.TEXT_ALIGN_LEFT


def _clip_rect(rect: fitz.Rect, page_rect: fitz.Rect) -> fitz.Rect:
    return fitz.Rect(
        max(page_rect.x0, rect.x0),
        max(page_rect.y0, rect.y0),
        min(page_rect.x1, rect.x1),
        min(page_rect.y1, rect.y1),
    )


def _render_rect(frame: LayoutFrame, page: fitz.Page) -> fitz.Rect:
    rect = fitz.Rect(frame.bbox)
    horizontal_padding = min(1.5, max(0.4, frame.font_size * 0.08))
    vertical_padding = min(2.0, max(0.7, frame.font_size * 0.1))
    return _clip_rect(
        fitz.Rect(
            rect.x0 - horizontal_padding,
            rect.y0 - vertical_padding,
            rect.x1 + horizontal_padding,
            rect.y1 + vertical_padding,
        ),
        page.rect,
    )


def _background_sample(page: fitz.Page, frame: LayoutFrame) -> dict[str, Any]:
    original = fitz.Rect(frame.bbox)
    padding = max(3.0, min(6.0, frame.font_size * 0.45))
    clip = _clip_rect(
        fitz.Rect(
            original.x0 - padding,
            original.y0 - padding,
            original.x1 + padding,
            original.y1 + padding,
        ),
        page.rect,
    )
    pixmap = page.get_pixmap(matrix=fitz.Matrix(1.5, 1.5), clip=clip, alpha=False)
    if pixmap.width < 3 or pixmap.height < 3:
        return {
            "color": (1.0, 1.0, 1.0),
            "complex": bool(frame.image_overlap > 0.01),
            "complex_reason": "image_overlap" if frame.image_overlap > 0.01 else None,
            "variation": 0.0,
            "legacy_complex": bool(frame.image_overlap > 0.01),
            "ink_fraction": 0.0,
        }
    pixels = np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(
        pixmap.height, pixmap.width, pixmap.n
    )[:, :, :3]
    border = max(1, min(pixmap.width, pixmap.height) // 12)
    border_pixels = np.concatenate(
        [
            pixels[:border].reshape(-1, 3),
            pixels[-border:].reshape(-1, 3),
            pixels[:, :border].reshape(-1, 3),
            pixels[:, -border:].reshape(-1, 3),
        ],
        axis=0,
    )
    initial_median = np.median(border_pixels, axis=0)
    initial_deviations = np.abs(border_pixels.astype(np.float32) - initial_median)
    legacy_variation = float(np.percentile(initial_deviations, 75))

    text_color = np.array(_rgb_from_pdf_color(frame.color), dtype=np.float32) * 255.0
    distance_to_text = np.max(
        np.abs(border_pixels.astype(np.float32) - text_color), axis=1
    )
    luminance = border_pixels.astype(np.float32).mean(axis=1)
    background_luminance = float(initial_median.mean())
    likely_ink = (distance_to_text <= 42.0) | (
        luminance <= max(42.0, background_luminance - 58.0)
    )
    non_ink = border_pixels[~likely_ink]
    if len(non_ink) < max(24, len(border_pixels) // 10):
        non_ink = border_pixels
        likely_ink = np.zeros(len(border_pixels), dtype=bool)

    median = np.median(non_ink, axis=0)
    non_ink_deviation = np.max(
        np.abs(non_ink.astype(np.float32) - median), axis=1
    )
    variation = float(np.percentile(non_ink_deviation, 90))
    varying_fraction = float(np.mean(non_ink_deviation > 28.0))
    plain_page_with_dense_ink = (
        float(np.min(median)) >= 245.0 and float(np.mean(likely_ink)) >= 0.10
    )
    textured = (
        variation > 24.0
        and varying_fraction > 0.12
        and not plain_page_with_dense_ink
    )
    image_overlap = frame.image_overlap > 0.01
    color = tuple(float(value / 255.0) for value in median)
    return {
        "color": color,
        "complex": image_overlap or textured,
        "complex_reason": (
            "image_overlap" if image_overlap else ("textured_background" if textured else None)
        ),
        "variation": round(variation, 3),
        "legacy_complex": legacy_variation > 18.0 or image_overlap,
        "ink_fraction": round(float(np.mean(likely_ink)), 4),
    }


def _trial_textbox(
    page: fitz.Page,
    rect: fitz.Rect,
    text: str,
    frame: LayoutFrame,
    font_size: float,
    font_name: str,
    font_file: str | None,
    line_height: float,
) -> float:
    shape = page.new_shape()
    return shape.insert_textbox(
        rect,
        text,
        fontname=font_name,
        fontfile=font_file,
        fontsize=font_size,
        lineheight=line_height,
        color=_rgb_from_pdf_color(frame.color),
        align=_fitz_alignment(frame.alignment, frame.role),
        rotate=frame.rotation,
    )


def _safe_prefix_break(text: str, length: int) -> int:
    if length >= len(text):
        return len(text)
    if length <= 1:
        return length
    if text[length - 1 : length].isalnum() and text[length : length + 1].isalnum():
        space = max(text.rfind(" ", max(0, length - 48), length), text.rfind("\n", 0, length))
        if space >= max(1, length - 48):
            return space + 1
    return length


def _maximum_fitting_prefix(
    page: fitz.Page,
    rect: fitz.Rect,
    text: str,
    frame: LayoutFrame,
    font_size: float,
    font_name: str,
    font_file: str | None,
    line_height: float,
) -> int:
    if not text:
        return 0
    if _trial_textbox(
        page, rect, text, frame, font_size, font_name, font_file, line_height
    ) >= 0.0:
        return len(text)
    low = 0
    high = len(text)
    while low + 1 < high:
        midpoint = (low + high) // 2
        candidate = text[:midpoint].rstrip()
        if candidate and _trial_textbox(
            page, rect, candidate, frame, font_size, font_name, font_file, line_height
        ) >= 0.0:
            low = midpoint
        else:
            high = midpoint
    return _safe_prefix_break(text, low)


def _flow_at_scale(
    document: fitz.Document,
    frames: list[LayoutFrame],
    text: str,
    scale: float,
    min_font_size: float,
    font_name: str,
    font_file: str | None,
    line_height: float,
) -> tuple[list[dict[str, Any]], str]:
    remaining = text.strip()
    segments: list[dict[str, Any]] = []
    for frame in frames:
        page = document[frame.page - 1]
        rect = _render_rect(frame, page)
        font_size = max(min_font_size, frame.font_size * scale)
        prefix_length = _maximum_fitting_prefix(
            page,
            rect,
            remaining,
            frame,
            font_size,
            font_name,
            font_file,
            line_height,
        )
        if prefix_length <= 0:
            segments.append(
                {
                    "frame_id": frame.id,
                    "text": "",
                    "font_size": font_size,
                    "rect": tuple(rect),
                }
            )
            continue
        segment = remaining[:prefix_length].strip()
        remaining = remaining[prefix_length:].lstrip()
        segments.append(
            {
                "frame_id": frame.id,
                "text": segment,
                "font_size": font_size,
                "rect": tuple(rect),
            }
        )
    return segments, remaining


def _union_bboxes(
    bboxes: list[tuple[float, float, float, float]],
) -> tuple[float, float, float, float]:
    return (
        min(item[0] for item in bboxes),
        min(item[1] for item in bboxes),
        max(item[2] for item in bboxes),
        max(item[3] for item in bboxes),
    )


def _toc_pages(layout: LayoutDocument) -> set[int]:
    result: set[int] = set()
    for page in layout.pages:
        lines = [line for frame in page.frames for line in frame.lines]
        numbered_rows = sum(1 for line in lines if TOC_LINE_PAGE_RE.search(line))
        has_contents_heading = any(
            frame.text.strip().upper() in {"CONTENTS", "TABLE OF CONTENTS"}
            for frame in page.frames
        )
        has_index_heading = any(
            INDEX_HEADING_RE.match(WHITESPACE_RE.sub(" ", frame.text).strip())
            for frame in page.frames
        )
        if has_index_heading:
            continue
        if has_contents_heading or (page.number <= 20 and numbered_rows >= 3):
            result.add(page.number)
    return result


def _toc_entries(
    frame: LayoutFrame, toc_pages: set[int]
) -> list[dict[str, Any]]:
    if frame.page not in toc_pages or not frame.line_bboxes:
        return []
    entries: list[dict[str, Any]] = []
    current_lines: list[str] = []
    current_bboxes: list[tuple[float, float, float, float]] = []
    for line, bbox in zip(frame.lines, frame.line_bboxes):
        current_lines.append(line)
        current_bboxes.append(bbox)
        match = TOC_LINE_PAGE_RE.search(line)
        if not match:
            continue
        entries.append(
            {
                "source": " ".join(current_lines).strip(),
                "page_label": match.group(1),
                "bbox": _union_bboxes(current_bboxes),
            }
        )
        current_lines = []
        current_bboxes = []
    return entries


def _split_toc_translation(
    translation: str, page_labels: list[str]
) -> tuple[list[str], str] | None:
    cursor = 0
    entries: list[str] = []
    for label in page_labels:
        pattern = re.compile(
            rf"(?:\.{{2,}}|…+)\s*{re.escape(label)}(?=\s|$)", re.IGNORECASE
        )
        match = pattern.search(translation, cursor)
        if not match:
            return None
        entries.append(translation[cursor : match.end()].strip())
        cursor = match.end()
    return entries, translation[cursor:].strip()


def _fit_toc_unit(
    document: fitz.Document,
    frames: list[LayoutFrame],
    translation: str,
    toc_pages: set[int],
    min_font_size: float,
    min_font_ratio: float,
    font_name: str,
    font_file: str | None,
    line_height: float,
) -> tuple[list[dict[str, Any]], float, str] | None:
    components: list[tuple[LayoutFrame, dict[str, Any]]] = []
    trailing_frames: list[LayoutFrame] = []
    saw_toc_entry = False
    for frame in frames:
        entries = _toc_entries(frame, toc_pages)
        if entries:
            if trailing_frames:
                return None
            saw_toc_entry = True
            components.extend((frame, entry) for entry in entries)
        elif saw_toc_entry:
            trailing_frames.append(frame)
        else:
            return None
    if not components:
        return None

    parsed = _split_toc_translation(
        translation, [entry["page_label"] for _, entry in components]
    )
    if parsed is None:
        return None
    translated_entries, remainder = parsed
    if trailing_frames and not remainder:
        return None
    if not trailing_frames and remainder:
        return None

    all_segments: list[dict[str, Any]] = []
    scales: list[float] = []
    for (frame, entry), translated_entry in zip(components, translated_entries):
        virtual_frame = dataclasses.replace(
            frame,
            bbox=entry["bbox"],
            text=entry["source"],
            lines=[entry["source"]],
            line_bboxes=[entry["bbox"]],
            alignment="left",
        )
        segments, scale, overflow = _fit_linked_frames(
            document,
            [virtual_frame],
            translated_entry,
            min_font_size,
            min_font_ratio,
            font_name,
            font_file,
            line_height,
        )
        if overflow:
            return all_segments + segments, min(scales + [scale]), overflow
        for segment in segments:
            segment["toc_row"] = True
        all_segments.extend(segments)
        scales.append(scale)

    if trailing_frames:
        segments, scale, overflow = _fit_linked_frames(
            document,
            trailing_frames,
            remainder,
            min_font_size,
            min_font_ratio,
            font_name,
            font_file,
            line_height,
        )
        if overflow:
            return all_segments + segments, min(scales + [scale]), overflow
        all_segments.extend(segments)
        scales.append(scale)

    return all_segments, min(scales, default=1.0), ""


def _fit_linked_frames(
    document: fitz.Document,
    frames: list[LayoutFrame],
    text: str,
    min_font_size: float,
    min_font_ratio: float,
    font_name: str,
    font_file: str | None,
    line_height: float,
) -> tuple[list[dict[str, Any]], float, str]:
    preferred_ratio = 1.0 if any(frame.role in {"heading", "header", "footer"} for frame in frames) else 0.96
    feasible_ratio = max(
        min_font_ratio,
        max((min_font_size / max(frame.font_size, 0.1) for frame in frames), default=min_font_ratio),
    )
    feasible_ratio = min(1.0, feasible_ratio)
    preferred_ratio = max(preferred_ratio, feasible_ratio)
    preferred_segments, preferred_remaining = _flow_at_scale(
        document,
        frames,
        text,
        preferred_ratio,
        min_font_size,
        font_name,
        font_file,
        line_height,
    )
    if not preferred_remaining:
        return preferred_segments, preferred_ratio, ""

    minimum_segments, minimum_remaining = _flow_at_scale(
        document,
        frames,
        text,
        feasible_ratio,
        min_font_size,
        font_name,
        font_file,
        line_height,
    )
    if minimum_remaining:
        return minimum_segments, feasible_ratio, minimum_remaining

    low = feasible_ratio
    high = preferred_ratio
    best_segments = minimum_segments
    for _ in range(9):
        midpoint = (low + high) / 2
        candidate_segments, candidate_remaining = _flow_at_scale(
            document,
            frames,
            text,
            midpoint,
            min_font_size,
            font_name,
            font_file,
            line_height,
        )
        if candidate_remaining:
            high = midpoint
        else:
            low = midpoint
            best_segments = candidate_segments
    return best_segments, low, ""


def _replace_citation_markers(
    text: str, markers: list[str], replacement: Callable[[str], str]
) -> str:
    result = text
    for index, marker in enumerate(markers):
        matches = list(re.finditer(rf"(?<!\d){re.escape(marker)}(?!\d)", result))
        sentinel = f"\ue000{index}\ue001"
        if matches:
            match = matches[-1]
            result = result[: match.start()] + sentinel + result[match.end() :]
        else:
            result = result.rstrip() + sentinel
        result = result.replace(sentinel, replacement(marker), 1)
    return result


def _citation_html(text: str, markers: list[str]) -> str:
    sentinels: dict[str, str] = {}

    def marker_html(marker: str) -> str:
        sentinel = f"CITATIONMARKER{len(sentinels):04d}TOKEN"
        sentinels[sentinel] = f"<sup>{html.escape(marker)}</sup>"
        return sentinel

    marked = _replace_citation_markers(text, markers, marker_html)
    escaped = html.escape(marked).replace("\n", "<br/>")
    for sentinel, replacement in sentinels.items():
        escaped = escaped.replace(sentinel, replacement)
    return escaped


SUPERSCRIPT_TRANSLATION = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")


def citation_superscript_text(text: str, markers: list[str]) -> str:
    return _replace_citation_markers(
        text, markers, lambda marker: marker.translate(SUPERSCRIPT_TRANSLATION)
    )


def _assign_citation_markers(
    segments: list[dict[str, Any]], markers: list[str]
) -> None:
    nonempty = [segment for segment in segments if segment.get("text")]
    if not nonempty:
        return
    for marker in markers:
        matching = [
            segment
            for segment in nonempty
            if re.search(rf"(?<!\d){re.escape(marker)}(?!\d)", segment["text"])
        ]
        target = matching[-1] if matching else nonempty[-1]
        target.setdefault("citation_markers", []).append(marker)


def _preflight_rich_segment(
    page_rect: fitz.Rect,
    frame: LayoutFrame,
    segment: dict[str, Any],
    font_file: str,
    line_height: float,
    minimum_font_size: float,
) -> bool:
    markers = [str(item) for item in segment.get("citation_markers", [])]
    if not markers or frame.rotation != 0:
        return True
    alignment = (
        frame.alignment
        if frame.role in {"heading", "header", "footer", "caption"}
        else "left"
    )
    css, archive = _html_css(
        font_file,
        float(segment["font_size"]),
        line_height,
        frame.color,
        alignment=alignment,
    )
    scale_low = min(
        1.0,
        minimum_font_size / max(float(segment["font_size"]), 0.1),
    )
    scratch = fitz.open()
    try:
        scratch_page = scratch.new_page(width=page_rect.width, height=page_rect.height)
        spare_height, scale = scratch_page.insert_htmlbox(
            fitz.Rect(segment["rect"]),
            _citation_html(segment["text"], markers),
            css=css,
            archive=archive,
            scale_low=scale_low,
        )
    finally:
        scratch.close()
    if spare_height < 0.0 or scale < scale_low - 0.001:
        return False
    segment["rich_scale_low"] = scale_low
    segment["rich_scale"] = scale
    segment["effective_font_size"] = float(segment["font_size"]) * scale
    return True


def _css_color(color: int) -> str:
    return f"#{int(color) & 0xFFFFFF:06x}"


def _html_css(
    font_file: str,
    font_size: float,
    line_height: float,
    color: int,
    alignment: str = "left",
) -> tuple[str, fitz.Archive]:
    path = Path(font_file)
    archive = fitz.Archive(str(path.parent))
    css = (
        f'@font-face {{font-family: layout; src: url("{path.name}");}} '
        f"body {{font-family: layout; font-size: {font_size:.4f}pt; "
        f"line-height: {line_height:.4f}; color: {_css_color(color)}; "
        f"text-align: {alignment}; margin: 0; padding: 0;}} "
        "p {margin: 0; padding: 0;} "
        "sup {font-size: 65%; vertical-align: super;} "
        ".reference {margin: 0 0 1.2pt 9pt; text-indent: -9pt;} "
        ".footnote {margin: 0 0 1pt 8pt; text-indent: -8pt;} "
        ".subheading {text-align: center; margin: 3pt 0 2pt 0;}"
    )
    return css, archive


def _citation_group_html(text: str, role: str) -> str:
    paragraphs: list[str] = []
    raw_lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not raw_lines:
        raw_lines = [text.strip()]
    for line in raw_lines:
        if role == "reference" and re.match(r"^[A-Za-z]\.?\s+", line) and len(line) < 90:
            paragraphs.append(f'<p class="subheading">{html.escape(line)}</p>')
            continue
        leading_note = FOOTNOTE_START_RE.match(line) if role == "footnote" else None
        if leading_note:
            marker = leading_note.group(1)
            body = line[leading_note.end() :].strip()
            paragraphs.append(
                f'<p class="footnote"><sup>{html.escape(marker)}</sup> '
                f"{html.escape(body)}</p>"
            )
            continue
        css_class = "reference" if role == "reference" else "footnote"
        paragraphs.append(f'<p class="{css_class}">{html.escape(line)}</p>')
    return "".join(paragraphs)


def _mixed_running_header(
    frame: LayoutFrame, page_width: float, page_height: float
) -> dict[str, Any] | None:
    """Return separately positioned heading / page-number spans from a merged block."""
    if frame.bbox[1] > page_height * 0.15 or len(frame.spans) < 2:
        return None
    number_spans = [
        span for span in frame.spans if PAGE_NUMBER_RE.fullmatch(span.text.strip())
    ]
    heading_spans = [
        span
        for span in frame.spans
        if not PAGE_NUMBER_RE.fullmatch(span.text.strip()) and span.text.strip()
    ]
    if len(number_spans) != 1 or len(heading_spans) != 1:
        return None
    number_span = number_spans[0]
    heading_span = heading_spans[0]
    heading_text = heading_span.text.strip()
    if len(heading_text) > 180:
        return None
    if abs(number_span.origin[1] - heading_span.origin[1]) > max(
        1.5, frame.font_size * 0.2
    ):
        return None
    heading_center = (heading_span.bbox[0] + heading_span.bbox[2]) / 2
    number_center = (number_span.bbox[0] + number_span.bbox[2]) / 2
    if page_width * 0.28 < number_center < page_width * 0.72:
        return None
    if abs(heading_center - page_width / 2) > page_width * 0.18:
        return None
    return {
        "number_span": number_span,
        "heading_span": heading_span,
        "heading_text": heading_text,
        "key": WHITESPACE_RE.sub(" ", heading_text).strip().casefold(),
    }


def _running_heading_translation(
    translation: str, page_number: str
) -> str | None:
    number_pattern = re.compile(
        rf"(?<!\d){re.escape(page_number)}(?!\d)"
    )

    def normalize_candidate(value: str) -> str | None:
        candidate = WHITESPACE_RE.sub(" ", value).strip(" .,:;|–—-")
        if not candidate or len(candidate) > 80:
            return None
        if REFERENCE_ENTRY_RE.match(candidate) or URL_RE.search(candidate):
            return None
        if re.search(r"\b(?:18|19|20)\d{2}\b", candidate):
            return None
        return candidate

    matches = [
        match
        for match in number_pattern.finditer(translation)
        if len(translation) - match.start() <= 100
    ]
    for match in reversed(matches):
        suffix_line = translation[match.end() :].split("\n", 1)[0]
        suffix = normalize_candidate(suffix_line)
        if suffix:
            return suffix

    nonempty_lines = [line.strip() for line in translation.splitlines() if line.strip()]
    edge_lines = list(dict.fromkeys(nonempty_lines[:1] + nonempty_lines[-1:]))
    for line in edge_lines:
        if len(line) > 100 or number_pattern.search(line) is None:
            continue
        candidate = normalize_candidate(number_pattern.sub(" ", line))
        if candidate:
            return candidate
    return None


def _strip_running_header_suffix(
    translation: str,
    header: dict[str, Any],
    heading_translation: str,
) -> tuple[str, bool]:
    page_number = header["number_span"].text.strip()
    headings = list(
        dict.fromkeys(
            value.strip()
            for value in (heading_translation, header["heading_text"])
            if value.strip()
        )
    )
    for heading in headings:
        number = re.escape(page_number)
        title = re.escape(heading).replace(r"\ ", r"\s+")
        suffix = re.compile(
            rf"(?:{number}\s*{title}|{title}\s*{number})[\s。．.]*$",
            re.IGNORECASE,
        )
        stripped, count = suffix.subn("", translation.rstrip())
        if count:
            return stripped.rstrip(), True
    return translation, False


def _header_only_running_heading_translation(
    translation: str, page_number: str
) -> str | None:
    compact = WHITESPACE_RE.sub(" ", translation).strip()
    if not compact or len(compact) > 100:
        return None
    if not re.search(rf"(?<!\d){re.escape(page_number)}(?!\d)", compact):
        return None
    return _running_heading_translation(compact, page_number)


def _fit_running_header(
    document: fitz.Document,
    frame: LayoutFrame,
    header: dict[str, Any],
    heading_translation: str,
    min_font_size: float,
    min_font_ratio: float,
    font_name: str,
    font_file: str | None,
    line_height: float,
) -> list[dict[str, Any]] | None:
    header_line_height = min(1.0, line_height)
    specs = [
        (header["number_span"], header["number_span"].text.strip(), "page_number", "left"),
        (header["heading_span"], heading_translation, "heading", "center"),
    ]
    planned: list[dict[str, Any]] = []
    for span, text, role, alignment in specs:
        virtual_frame = dataclasses.replace(
            frame,
            bbox=span.bbox,
            text=text,
            lines=[text],
            line_bboxes=[span.bbox],
            font_name=span.font_name,
            font_size=span.font_size,
            color=span.color,
            flags=span.flags,
            alignment=alignment,
            role=role,
            spans=[span],
        )
        segments, _, remaining = _fit_linked_frames(
            document,
            [virtual_frame],
            text,
            min_font_size,
            min_font_ratio,
            font_name,
            font_file,
            header_line_height,
        )
        if remaining:
            if role != "heading" or text == header["heading_text"]:
                return None
            virtual_frame = dataclasses.replace(
                virtual_frame,
                text=header["heading_text"],
                lines=[header["heading_text"]],
            )
            segments, _, remaining = _fit_linked_frames(
                document,
                [virtual_frame],
                header["heading_text"],
                min_font_size,
                min_font_ratio,
                font_name,
                font_file,
                header_line_height,
            )
            if remaining:
                return None
        planned.extend(
            {
                "frame": virtual_frame,
                "segment": segment,
                "line_height": header_line_height,
            }
            for segment in segments
        )
    return planned


def _fit_citation_group(
    page_rect: fitz.Rect,
    frames: list[LayoutFrame],
    translation: str,
    font_file: str,
    min_font_size: float,
    min_font_ratio: float,
    line_height: float,
) -> dict[str, Any] | None:
    rect = fitz.Rect(_union_bboxes([frame.bbox for frame in frames]))
    rect = _clip_rect(rect, page_rect)
    source_size = float(np.median([frame.font_size for frame in frames]))
    base_font_size = max(min_font_size, source_size * 0.96)
    floor = max(min_font_size, source_size * min_font_ratio)
    scale_low = min(1.0, floor / max(base_font_size, 0.1))
    color = max(
        (frame.color for frame in frames),
        key=lambda value: sum(frame.color == value for frame in frames),
    )
    css, archive = _html_css(
        font_file, base_font_size, line_height, color, alignment="left"
    )
    content = _citation_group_html(translation, frames[0].role)
    scratch = fitz.open()
    try:
        scratch_page = scratch.new_page(width=page_rect.width, height=page_rect.height)
        spare_height, scale = scratch_page.insert_htmlbox(
            rect,
            content,
            css=css,
            archive=archive,
            scale_low=scale_low,
        )
    finally:
        scratch.close()
    if spare_height < 0.0 or scale < scale_low - 0.001:
        return None
    return {
        "frame_ids": [frame.id for frame in frames],
        "rect": tuple(rect),
        "html": content,
        "css": css,
        "scale_low": scale_low,
        "scale": scale,
        "font_size": base_font_size * scale,
    }


def _draw_citation_group(
    page: fitz.Page, plan: dict[str, Any], font_file: str
) -> None:
    path = Path(font_file)
    archive = fitz.Archive(str(path.parent))
    spare_height, scale = page.insert_htmlbox(
        fitz.Rect(plan["rect"]),
        plan["html"],
        css=plan["css"],
        archive=archive,
        scale_low=float(plan["scale_low"]),
    )
    if spare_height < 0.0 or scale < float(plan["scale_low"]) - 0.001:
        raise LayoutError("Citation text stopped fitting during final draw.")


def _draw_segment(
    page: fitz.Page,
    frame: LayoutFrame,
    segment: dict[str, Any],
    font_name: str,
    font_file: str | None,
    line_height: float,
) -> None:
    if not segment["text"]:
        return
    markers = [str(item) for item in segment.get("citation_markers", [])]
    if markers and font_file and frame.rotation == 0:
        alignment = (
            frame.alignment
            if frame.role in {"heading", "header", "footer", "caption"}
            else "left"
        )
        css, archive = _html_css(
            font_file,
            float(segment["font_size"]),
            line_height,
            frame.color,
            alignment=alignment,
        )
        scale_low = float(segment.get("rich_scale_low", 1.0))
        spare_height, scale = page.insert_htmlbox(
            fitz.Rect(segment["rect"]),
            _citation_html(segment["text"], markers),
            css=css,
            archive=archive,
            scale_low=scale_low,
            rotate=frame.rotation,
        )
        if spare_height >= 0.0 and scale >= scale_low - 0.001:
            segment["rich_scale"] = scale
            segment["effective_font_size"] = float(segment["font_size"]) * scale
            return
        segment["citation_superscript_fallback"] = True
    shape = page.new_shape()
    result = shape.insert_textbox(
        fitz.Rect(segment["rect"]),
        segment["text"],
        fontname=font_name,
        fontfile=font_file,
        fontsize=float(segment["font_size"]),
        lineheight=line_height,
        color=_rgb_from_pdf_color(frame.color),
        align=_fitz_alignment(frame.alignment, frame.role),
        rotate=frame.rotation,
    )
    if result < 0.0:
        raise LayoutError(f"Text stopped fitting during final draw for {frame.id}.")
    shape.commit(overlay=True)


def _current_image_rects(page: fitz.Page) -> list[tuple[float, float, float, float]]:
    return _page_image_rects(page)


def _capture_links(document: fitz.Document) -> list[list[dict[str, Any]]]:
    return [[dict(link) for link in page.get_links()] for page in document]


def _restorable_link(link: dict[str, Any], page_count: int) -> dict[str, Any]:
    restored = dict(link)
    restored.pop("xref", None)
    restored.pop("id", None)
    if restored.get("kind") == fitz.LINK_NAMED and not restored.get("nameddest"):
        try:
            target_page = int(restored.get("page"))
        except (TypeError, ValueError):
            target_page = 0
        target_page = min(max(0, target_page), max(0, page_count - 1))
        restored = {
            "kind": fitz.LINK_GOTO,
            "from": restored["from"],
            "page": target_page,
            "to": fitz.Point(0, 0),
            "zoom": 0.0,
        }
    return restored


def _restore_links(document: fitz.Document, saved_links: list[list[dict[str, Any]]]) -> None:
    for page_index, links in enumerate(saved_links):
        page = document[page_index]
        for existing in page.get_links():
            page.delete_link(existing)
        for link in links:
            page.insert_link(_restorable_link(link, len(document)))


def _rounded_rects(rects: list[tuple[float, float, float, float]]) -> list[tuple[float, ...]]:
    return sorted(tuple(round(value, 2) for value in rect) for rect in rects)


def validate_preserved_output(
    layout: LayoutDocument, input_pdf: Path, output_pdf: Path
) -> dict[str, Any]:
    geometry_mismatches: list[int] = []
    image_mismatches: list[int] = []
    with fitz.open(input_pdf) as source, fitz.open(output_pdf) as output:
        for page_index in range(min(len(source), len(output))):
            expected = layout.pages[page_index]
            actual = output[page_index]
            if (
                abs(actual.rect.width - expected.width) > 0.02
                or abs(actual.rect.height - expected.height) > 0.02
                or actual.rotation != expected.rotation
            ):
                geometry_mismatches.append(page_index + 1)
            if _rounded_rects(expected.image_rects) != _rounded_rects(_current_image_rects(actual)):
                image_mismatches.append(page_index + 1)
        source_links = sum(len(page.get_links()) for page in source)
        output_links = sum(len(page.get_links()) for page in output)
        source_toc = len(source.get_toc(simple=False))
        output_toc = len(output.get_toc(simple=False))
        metadata_keys = ("title", "author", "subject", "keywords")
        source_metadata = {key: source.metadata.get(key) or "" for key in metadata_keys}
        output_metadata = {key: output.metadata.get(key) or "" for key in metadata_keys}
        page_count_match = len(source) == len(output) == layout.page_count

    return {
        "page_count_match": page_count_match,
        "page_count": layout.page_count,
        "geometry_mismatch_pages": geometry_mismatches,
        "image_mismatch_pages": image_mismatches,
        "links_before": source_links,
        "links_after": output_links,
        "links_preserved": source_links == output_links,
        "toc_before": source_toc,
        "toc_after": output_toc,
        "toc_preserved": source_toc == output_toc,
        "metadata_before": source_metadata,
        "metadata_after": output_metadata,
        "metadata_preserved": source_metadata == output_metadata,
        "structural_checks_passed": (
            page_count_match
            and not geometry_mismatches
            and not image_mismatches
            and source_links == output_links
            and source_toc == output_toc
            and source_metadata == output_metadata
        ),
    }


def compose_preserved_pdf(
    input_pdf: Path,
    output_pdf: Path,
    layout: LayoutDocument,
    units: list[SemanticUnit],
    translations: dict[str, str],
    *,
    font_path: Path | None = None,
    min_font_size: float = 6.0,
    min_font_ratio: float = 0.65,
    line_height: float = 1.18,
    secondary_min_font_size: float = 5.0,
    secondary_min_font_ratio: float = 0.55,
    secondary_line_height: float = 1.05,
    complex_background_policy: str = "skip",
    citation_groups: list[CitationGroup] | None = None,
    citation_translations: dict[str, str] | None = None,
    citation_stats: dict[str, Any] | None = None,
    subset_fonts: bool = True,
) -> dict[str, Any]:
    if complex_background_policy not in {"skip", "fill"}:
        raise LayoutError("complex_background_policy must be 'skip' or 'fill'.")
    frame_map = layout.frame_map()
    translations = dict(translations)
    resolved_font = resolve_cjk_font(font_path)
    font_name = "layout-cjk"
    font_file = str(resolved_font)
    toc_pages = _toc_pages(layout)
    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    issues: list[dict[str, Any]] = []
    plan_by_unit: dict[str, dict[str, Any]] = {}
    flow_plans: list[dict[str, Any]] = []
    citation_plans: list[dict[str, Any]] = []
    running_header_plans: list[dict[str, Any]] = []
    replaced_frames: set[str] = set()
    citation_groups = citation_groups or []
    citation_translations = citation_translations or {}
    citation_stats = citation_stats or {}
    unit_indexes = {unit.id: index for index, unit in enumerate(units)}
    units_by_id = {unit.id: unit for unit in units}
    unit_for_frame = {
        frame_id: unit.id for unit in units for frame_id in unit.frame_ids
    }
    suspicious_by_page: dict[int, list[str]] = {}
    for unit in units:
        translation = (translations.get(unit.id) or "").strip()
        if len(unit.pages) != 1 or not translation:
            continue
        if (
            unit.char_count <= 40
            and len(translation) > max(45, unit.char_count * 3)
        ):
            suspicious_by_page.setdefault(unit.pages[0], []).append(unit.id)
    preserved_layout_pages: set[int] = set()
    for page in layout.pages:
        translatable_frames = [frame for frame in page.frames if frame.translatable]
        short_frames = [frame for frame in translatable_frames if len(frame.text) <= 40]
        x_columns = {round(frame.bbox[0] / 20) for frame in short_frames}
        if (
            len(translatable_frames) >= 8
            and len(short_frames) >= 5
            and len(x_columns) >= 3
            and len(suspicious_by_page.get(page.number, [])) >= 2
        ):
            preserved_layout_pages.add(page.number)
            issues.append(
                {
                    "type": "semantic_alignment_page_preserved",
                    "pages": [page.number],
                    "suspicious_unit_ids": suspicious_by_page[page.number],
                }
            )

    with fitz.open(input_pdf) as document:
        saved_links = _capture_links(document)
        backgrounds = {
            frame.id: _background_sample(document[frame.page - 1], frame)
            for page in layout.pages
            for frame in page.frames
        }

        active_citation_groups = [
            group for group in citation_groups if citation_translations.get(group.id)
        ]
        running_headers: dict[str, dict[str, Any]] = {}
        translated_heading_candidates: dict[str, list[str]] = {}
        for page in layout.pages:
            for frame in page.frames:
                mixed_header = _mixed_running_header(
                    frame, page.width, page.height
                )
                if mixed_header is None:
                    continue
                running_headers[frame.id] = mixed_header
        realigned_followup_by_owner: dict[str, str] = {}
        realigned_followup_units: set[str] = set()
        for frame_id, mixed_header in running_headers.items():
            owner_id = unit_for_frame.get(frame_id)
            if owner_id is None:
                continue
            owner_index = unit_indexes[owner_id]
            if owner_index + 1 >= len(units):
                continue
            next_unit = units[owner_index + 1]
            if next_unit.pages != [frame_map[frame_id].page]:
                continue
            page_number = mixed_header["number_span"].text.strip()
            heading_candidate = _header_only_running_heading_translation(
                translations.get(next_unit.id, ""), page_number
            )
            if heading_candidate is None:
                continue
            translated_heading_candidates.setdefault(
                mixed_header["key"], []
            ).append(heading_candidate)
            next_frames = [frame_map[item] for item in next_unit.frame_ids]
            if (
                len(units_by_id[owner_id].pages) < 2
                or not next_frames
                or not all(frame.role == "body" for frame in next_frames)
            ):
                continue
            realigned_followup_by_owner[owner_id] = next_unit.id
            realigned_followup_units.add(next_unit.id)
        running_header_translation_realignments = len(realigned_followup_by_owner)

        for frame_id, mixed_header in running_headers.items():
            unit_id = unit_for_frame.get(frame_id)
            unit_translation = translations.get(unit_id, "") if unit_id else ""
            candidate = _running_heading_translation(
                unit_translation,
                mixed_header["number_span"].text.strip(),
            )
            if (
                candidate is None
                and unit_id is not None
                and units_by_id[unit_id].frame_ids == [frame_id]
            ):
                page_number = mixed_header["number_span"].text.strip()
                candidate = _running_heading_translation(
                    f"{unit_translation} {page_number}", page_number
                )
            if candidate:
                translated_heading_candidates.setdefault(
                    mixed_header["key"], []
                ).append(candidate)
        translated_running_headings = {
            key: Counter(candidates).most_common(1)[0][0]
            for key, candidates in translated_heading_candidates.items()
        }
        planned_running_header_frames: set[str] = set()
        for frame_id, mixed_header in running_headers.items():
            frame = frame_map[frame_id]
            if frame.page in preserved_layout_pages:
                continue
            heading_translation = translated_running_headings.get(
                mixed_header["key"], mixed_header["heading_text"]
            )
            header_plan = _fit_running_header(
                document,
                frame,
                mixed_header,
                heading_translation,
                min_font_size,
                min_font_ratio,
                font_name,
                font_file,
                line_height,
            )
            if header_plan is None:
                continue
            running_header_plans.extend(header_plan)
            planned_running_header_frames.add(frame_id)
            replaced_frames.add(frame_id)
        citation_reserved_frames = {
            frame_id for group in active_citation_groups for frame_id in group.frame_ids
        }
        for group in active_citation_groups:
            if group.page in preserved_layout_pages:
                continue
            frames = [frame_map[frame_id] for frame_id in group.frame_ids]
            citation_translation = citation_translations[group.id]
            mixed_header = running_headers.get(frames[0].id) if frames else None
            if (
                mixed_header is not None
                and frames[0].id in planned_running_header_frames
            ):
                translated_lines = citation_translation.splitlines()
                if len(frames) > 1 and len(translated_lines) > 1:
                    frames = frames[1:]
                    citation_translation = "\n".join(translated_lines[1:]).strip()
            complex_frames = [
                frame
                for frame in frames
                if backgrounds[frame.id]["complex"]
            ]
            if complex_frames and complex_background_policy == "skip":
                image_frames = [
                    frame.id
                    for frame in complex_frames
                    if backgrounds[frame.id]["complex_reason"] == "image_overlap"
                ]
                issues.append(
                    {
                        "citation_group_id": group.id,
                        "type": (
                            "genuine_image_overlap_skipped"
                            if image_frames
                            else "complex_background_skipped"
                        ),
                        "pages": [group.page],
                        "frame_ids": [frame.id for frame in complex_frames],
                    }
                )
                continue
            group_plan = _fit_citation_group(
                document[group.page - 1].rect,
                frames,
                citation_translation,
                font_file,
                secondary_min_font_size,
                secondary_min_font_ratio,
                secondary_line_height,
            )
            if group_plan is None:
                issues.append(
                    {
                        "citation_group_id": group.id,
                        "type": "citation_overflow",
                        "pages": [group.page],
                        "minimum_font_size": secondary_min_font_size,
                    }
                )
                continue
            group_plan.update(
                {
                    "citation_group_id": group.id,
                    "role": group.role,
                    "page": group.page,
                    "member_unit_ids": group.member_unit_ids,
                }
            )
            citation_plans.append(group_plan)
            replaced_frames.update(group.frame_ids)

        overflow_candidates: dict[str, dict[str, Any]] = {}
        running_header_suffixes_stripped = 0

        for unit in units:
            translation = (translations.get(unit.id) or "").strip()
            frames = [frame_map[frame_id] for frame_id in unit.frame_ids]
            if unit.id in realigned_followup_units:
                continue
            planned_unit_ids = [unit.id]
            if any(page in preserved_layout_pages for page in unit.pages):
                continue
            reserved = [frame.id for frame in frames if frame.id in citation_reserved_frames]
            if reserved:
                if all(frame.id in citation_reserved_frames for frame in frames):
                    continue
                issues.append(
                    {
                        "unit_id": unit.id,
                        "type": "citation_partial_unit_preserved",
                        "pages": unit.pages,
                        "frame_ids": reserved,
                    }
                )
                continue
            if not translation:
                issues.append({"unit_id": unit.id, "type": "missing_translation", "pages": unit.pages})
                continue
            unit_running_headers = [
                frame
                for frame in frames
                if frame.id in planned_running_header_frames
            ]
            if unit_running_headers:
                for header_frame in unit_running_headers:
                    mixed_header = running_headers[header_frame.id]
                    heading_translation = translated_running_headings.get(
                        mixed_header["key"], mixed_header["heading_text"]
                    )
                    translation, stripped = _strip_running_header_suffix(
                        translation, mixed_header, heading_translation
                    )
                    running_header_suffixes_stripped += int(stripped)
                frames = [
                    frame
                    for frame in frames
                    if frame.id not in planned_running_header_frames
                ]
                followup_id = realigned_followup_by_owner.get(unit.id)
                if followup_id is not None:
                    frames.extend(
                        frame_map[frame_id]
                        for frame_id in units_by_id[followup_id].frame_ids
                    )
                    planned_unit_ids.append(followup_id)
                if not frames:
                    plan_by_unit[unit.id] = {
                        "unit_id": unit.id,
                        "unit_ids": planned_unit_ids,
                        "pages": unit.pages,
                        "scale": 1.0,
                        "segments": [],
                        "line_height": line_height,
                        "page_local_reflow": False,
                        "running_header": True,
                    }
                    continue
                if not translation:
                    plan_by_unit[unit.id] = {
                        "unit_id": unit.id,
                        "unit_ids": planned_unit_ids,
                        "pages": unit.pages,
                        "scale": 1.0,
                        "segments": [],
                        "line_height": line_height,
                        "page_local_reflow": False,
                        "running_header_suffix_only": True,
                    }
                    continue
            complex_frame_objects = [
                frame for frame in frames if backgrounds[frame.id]["complex"]
            ]
            if complex_frame_objects and complex_background_policy == "skip":
                image_frames = [
                    frame.id
                    for frame in complex_frame_objects
                    if backgrounds[frame.id]["complex_reason"] == "image_overlap"
                ]
                issues.append(
                    {
                        "unit_id": unit.id,
                        "type": (
                            "genuine_image_overlap_skipped"
                            if image_frames
                            else "complex_background_skipped"
                        ),
                        "pages": unit.pages,
                        "frame_ids": [frame.id for frame in complex_frame_objects],
                    }
                )
                continue
            secondary = all(
                frame.role in {"footnote", "reference", "caption"} for frame in frames
            )
            fit_min_size = secondary_min_font_size if secondary else min_font_size
            fit_min_ratio = secondary_min_font_ratio if secondary else min_font_ratio
            fit_line_height = secondary_line_height if secondary else line_height
            toc_fit = _fit_toc_unit(
                document,
                frames,
                translation,
                toc_pages,
                fit_min_size,
                fit_min_ratio,
                font_name,
                font_file,
                fit_line_height,
            )
            if toc_fit is None:
                segments, scale, remaining = _fit_linked_frames(
                    document,
                    frames,
                    translation,
                    fit_min_size,
                    fit_min_ratio,
                    font_name,
                    font_file,
                    fit_line_height,
                )
            else:
                segments, scale, remaining = toc_fit
            if remaining:
                overflow_candidates[unit.id] = {
                    "unit": unit,
                    "frames": frames,
                    "remaining": remaining,
                    "scale": scale,
                    "line_height": fit_line_height,
                }
                continue
            markers = [marker for frame in frames for marker in citation_markers(frame)]
            if markers:
                _assign_citation_markers(segments, markers)
            plan_by_unit[unit.id] = {
                "unit_id": unit.id,
                "unit_ids": planned_unit_ids,
                "pages": unit.pages,
                "scale": round(scale, 4),
                "segments": segments,
                "line_height": fit_line_height,
                "page_local_reflow": False,
            }

        recovered_overflow_units: set[str] = set()
        reflow_member_units: set[str] = set()
        for unit_id in sorted(overflow_candidates, key=lambda item: unit_indexes[item]):
            if unit_id in recovered_overflow_units:
                continue
            unit = units_by_id[unit_id]
            candidate = overflow_candidates[unit_id]
            if len(unit.pages) != 1 or unit.pages[0] in toc_pages:
                continue
            if not all(frame.role == "body" for frame in candidate["frames"]):
                continue
            center = unit_indexes[unit_id]
            member_indexes = [center]
            for distance in range(1, 4):
                for neighbor_index in (center - distance, center + distance):
                    if neighbor_index < 0 or neighbor_index >= len(units):
                        continue
                    neighbor = units[neighbor_index]
                    if len(neighbor.pages) != 1 or neighbor.pages != unit.pages:
                        continue
                    neighbor_frames = [frame_map[item] for item in neighbor.frame_ids]
                    if not all(frame.role == "body" for frame in neighbor_frames):
                        continue
                    if any(frame.id in citation_reserved_frames for frame in neighbor_frames):
                        continue
                    if any(backgrounds[frame.id]["complex"] for frame in neighbor_frames):
                        continue
                    if not translations.get(neighbor.id):
                        continue
                    member_indexes.append(neighbor_index)
                if len(member_indexes) >= 5:
                    break
            member_indexes = sorted(set(member_indexes))[:5]
            if len(member_indexes) < 2:
                continue
            members = [units[index] for index in member_indexes]
            if any(member.id in reflow_member_units for member in members):
                continue
            flow_frames = sorted(
                [frame_map[frame_id] for member in members for frame_id in member.frame_ids],
                key=lambda frame: (frame.page, frame.bbox[1], frame.bbox[0]),
            )
            flow_text_parts: list[str] = []
            flow_markers: list[str] = []
            for member in members:
                member_markers = [
                    marker
                    for frame_id in member.frame_ids
                    for marker in citation_markers(frame_map[frame_id])
                ]
                flow_markers.extend(member_markers)
                flow_text_parts.append(translations[member.id].strip())
            flow_segments, flow_scale, flow_remaining = _fit_linked_frames(
                document,
                flow_frames,
                "\n\n".join(flow_text_parts),
                min_font_size,
                min_font_ratio,
                font_name,
                font_file,
                line_height,
            )
            if flow_remaining:
                continue
            _assign_citation_markers(flow_segments, flow_markers)
            for member in members:
                plan_by_unit.pop(member.id, None)
                if member.id in overflow_candidates:
                    recovered_overflow_units.add(member.id)
                reflow_member_units.add(member.id)
            flow_plans.append(
                {
                    "unit_id": unit_id,
                    "unit_ids": [member.id for member in members],
                    "pages": unit.pages,
                    "scale": round(flow_scale, 4),
                    "segments": flow_segments,
                    "line_height": line_height,
                    "page_local_reflow": True,
                }
            )

        for unit_id, candidate in overflow_candidates.items():
            if unit_id in recovered_overflow_units:
                continue
            issues.append(
                {
                    "unit_id": unit_id,
                    "type": "overflow",
                    "pages": candidate["unit"].pages,
                    "remaining_characters": len(candidate["remaining"]),
                    "remaining_preview": candidate["remaining"][:160],
                    "minimum_scale": round(candidate["scale"], 4),
                }
            )

        render_plans = list(plan_by_unit.values()) + flow_plans
        for plan in render_plans:
            for unit_id in plan["unit_ids"]:
                replaced_frames.update(units_by_id[unit_id].frame_ids)

        for frame_id in replaced_frames:
            frame = frame_map[frame_id]
            background = backgrounds[frame_id]
            page = document[frame.page - 1]
            page.add_redact_annot(
                _render_rect(frame, page), fill=background["color"], cross_out=False
            )
        for page in document:
            page.apply_redactions(images=0, graphics=0, text=0)

        for plan in render_plans:
            for segment in plan["segments"]:
                frame = frame_map[segment["frame_id"]]
                _draw_segment(
                    document[frame.page - 1],
                    frame,
                    segment,
                    font_name,
                    font_file,
                    float(plan["line_height"]),
                )

        for plan in citation_plans:
            _draw_citation_group(document[plan["page"] - 1], plan, font_file)

        for item in running_header_plans:
            frame = item["frame"]
            _draw_segment(
                document[frame.page - 1],
                frame,
                item["segment"],
                font_name,
                font_file,
                float(item["line_height"]),
            )

        _restore_links(document, saved_links)
        fonts_subset = subset_fonts and len(document) <= 100
        if fonts_subset:
            try:
                document.subset_fonts(fallback=True)
            except RuntimeError:
                fonts_subset = False
        document.save(output_pdf, garbage=4, deflate=True, clean=True)

    structural = validate_preserved_output(layout, input_pdf, output_pdf)
    rendered_unit_ids = {
        unit_id for plan in render_plans for unit_id in plan["unit_ids"]
    }
    rendered_unit_ids.update(
        unit_id for plan in citation_plans for unit_id in plan["member_unit_ids"]
    )
    rendered_font_sizes = [
        float(segment.get("effective_font_size", segment["font_size"]))
        for plan in render_plans
        for segment in plan["segments"]
        if segment.get("text")
    ] + [float(plan["font_size"]) for plan in citation_plans] + [
        float(item["segment"].get("effective_font_size", item["segment"]["font_size"]))
        for item in running_header_plans
    ]
    role_counts = {
        role: sum(1 for page in layout.pages for frame in page.frames if frame.role == role)
        for role in (
            "body",
            "heading",
            "caption",
            "footnote",
            "reference",
            "header",
            "footer",
            "page_number",
        )
    }
    false_background_recoveries = sum(
        1
        for background in backgrounds.values()
        if background.get("legacy_complex") and not background["complex"]
    )
    report = {
        "schema_version": LAYOUT_SCHEMA_VERSION,
        "input_pdf": str(input_pdf),
        "output_pdf": str(output_pdf),
        "unit_count": len(units),
        "translated_units": len(rendered_unit_ids),
        "replaced_frames": len(replaced_frames),
        "cross_page_units": sum(1 for unit in units if unit.crosses_page),
        "toc_pages": sorted(toc_pages),
        "toc_rows_rendered": sum(
            1
            for plan in render_plans
            for segment in plan["segments"]
            if segment.get("toc_row")
        ),
        "complex_background_policy": complex_background_policy,
        "role_counts": role_counts,
        "citation_group_count": len(citation_groups),
        "citation_groups_rendered": len(citation_plans),
        "running_header_frames_detected": len(running_headers),
        "running_headers_recovered": len(planned_running_header_frames),
        "running_header_suffixes_stripped": running_header_suffixes_stripped,
        "running_header_translation_realignments": running_header_translation_realignments,
        "citation_groups_refreshed": int(citation_stats.get("refreshed", 0)),
        "citation_parse_fallbacks": int(citation_stats.get("parse_fallbacks", 0)),
        "false_background_recoveries": false_background_recoveries,
        "genuine_image_skips": sum(
            1 for issue in issues if issue["type"] == "genuine_image_overlap_skipped"
        ),
        "page_local_reflow_recoveries": len(flow_plans),
        "preserved_layout_pages": sorted(preserved_layout_pages),
        "remaining_overflow": sum(
            1 for issue in issues if issue["type"] in {"overflow", "citation_overflow"}
        ),
        "smallest_rendered_font_size": (
            round(min(rendered_font_sizes), 3) if rendered_font_sizes else None
        ),
        "citation_superscript_fallbacks": sum(
            1
            for plan in render_plans
            for segment in plan["segments"]
            if segment.get("citation_superscript_fallback")
        ),
        "fonts_subset": fonts_subset,
        "font_subsetting_skipped": (
            "disabled by caller" if not subset_fonts else None
        ),
        "font": str(resolved_font),
        "issues": issues,
        "issue_count": len(issues),
        "structural": structural,
        "render_plans": render_plans,
    }
    return report
