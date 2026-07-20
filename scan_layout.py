#!/usr/bin/env python3
"""Scan-aware paragraph reconstruction for OCR-layer PDFs.

The normal fixed-layout extractor is intentionally conservative around images.
That is appropriate for digital PDFs, but a scanned book commonly represents
every page as one full-page image plus an OCR text layer.  This module treats
those full-page images as page backgrounds for reading-order reconstruction
while retaining their image-overlap metadata for safe PDF composition.
"""

from __future__ import annotations

import dataclasses
import hashlib
import re
import statistics
from typing import Iterable

from preserve_layout import LayoutDocument, LayoutFrame, LayoutPage, SemanticUnit, TranslationBatch


SCAN_LAYOUT_VERSION = "scan-layout-v1"
SENTENCE_END_RE = re.compile(r"[.!?。！？][\"'’”»\])}]*$")
TOC_ROW_RE = re.compile(r"(?:\.{2,}|\s)(?:\d{1,4}|[ivxlcdmIVXLCDM]{1,12})\s*$")
WHITESPACE_RE = re.compile(r"\s+")
SOFT_HYPHEN_RE = re.compile(r"([A-Za-z])(?:\u00ad|¬)\s+([a-z])")
BROKEN_SLASH_HYPHEN_RE = re.compile(r"\s*-/\s*")


@dataclasses.dataclass(frozen=True)
class ScanLayoutStats:
    page_count: int
    scanned_page_count: int
    scanned_page_ratio: float
    translatable_frame_count: int
    semantic_unit_count: int
    joined_frame_count: int
    multi_frame_unit_count: int
    cross_page_unit_count: int
    incomplete_body_unit_count: int
    background_image_coverage: float


def _rect_area(rect: tuple[float, float, float, float]) -> float:
    return max(0.0, rect[2] - rect[0]) * max(0.0, rect[3] - rect[1])


def _page_area(page: LayoutPage) -> float:
    return max(1.0, page.width * page.height)


def page_is_scanned_background(
    page: LayoutPage, background_image_coverage: float = 0.55
) -> bool:
    """Return whether a page has an image covering most of its canvas."""

    page_area = _page_area(page)
    return any(
        min(1.0, _rect_area(rect) / page_area) >= background_image_coverage
        for rect in page.image_rects
    )


def normalize_ocr_text(text: str) -> str:
    """Normalize common OCR line-wrap artifacts without rewriting prose."""

    normalized = text.replace("\u00a0", " ").replace("\ufeff", "")
    normalized = SOFT_HYPHEN_RE.sub(r"\1\2", normalized)
    normalized = BROKEN_SLASH_HYPHEN_RE.sub(" ", normalized)
    return WHITESPACE_RE.sub(" ", normalized).strip()


def _normalize_scan_roles(
    layout: LayoutDocument, background_image_coverage: float
) -> tuple[set[int], set[str]]:
    """Correct captions caused solely by the full-page scan image.

    The base extractor marks ordinary OCR text as a caption when it is close to
    an image.  On a scanned page every frame is close to the background image,
    so normal-size "caption" frames are restored to body text.  Genuinely small
    captions, dates, and signatures remain captions.
    """

    scanned_pages: set[int] = set()
    promoted_caption_ids: set[str] = set()
    for page in layout.pages:
        if not page_is_scanned_background(page, background_image_coverage):
            continue
        scanned_pages.add(page.number)
        candidate_sizes = [
            frame.font_size
            for frame in page.frames
            if frame.translatable and frame.role in {"body", "caption"}
        ]
        if not candidate_sizes:
            continue
        median_size = statistics.median(candidate_sizes)
        for frame in page.frames:
            if (
                frame.role == "caption"
                and frame.translatable
                and frame.font_size >= median_size * 0.92
            ):
                promoted_caption_ids.add(frame.id)
                frame.role = "body"
    return scanned_pages, promoted_caption_ids


def _starts_lower(text: str) -> bool:
    candidate = re.sub(r"^[\s\"'‘’“”(\[{—–-]+", "", text)
    return bool(candidate[:1] and candidate[:1].islower())


def _looks_structural(frame: LayoutFrame) -> bool:
    text = normalize_ocr_text(frame.text)
    if frame.role in {"heading", "header", "footer", "page_number"}:
        return True
    if TOC_ROW_RE.search(text):
        return True
    letters = [character for character in text if character.isalpha()]
    uppercase_ratio = (
        sum(1 for character in letters if character.isupper()) / len(letters)
        if letters
        else 0.0
    )
    return len(text) <= 90 and len(letters) >= 3 and uppercase_ratio >= 0.88


def _flow_role(frame: LayoutFrame) -> str | None:
    if not frame.translatable or _looks_structural(frame):
        return None
    if frame.role == "body":
        return "body"
    if frame.role in {"footnote", "reference", "caption"}:
        return frame.role
    return None


def _horizontal_compatibility(
    previous: LayoutFrame, following: LayoutFrame, page_width: float
) -> bool:
    left_delta = abs(previous.bbox[0] - following.bbox[0])
    previous_width = max(1.0, previous.bbox[2] - previous.bbox[0])
    following_width = max(1.0, following.bbox[2] - following.bbox[0])
    overlap = max(
        0.0,
        min(previous.bbox[2], following.bbox[2])
        - max(previous.bbox[0], following.bbox[0]),
    )
    overlap_ratio = overlap / max(1.0, min(previous_width, following_width))
    width_ratio = min(previous_width, following_width) / max(
        previous_width, following_width
    )
    previous_center = (previous.bbox[0] + previous.bbox[2]) / 2
    following_center = (following.bbox[0] + following.bbox[2]) / 2
    aligned_centers = (
        previous.alignment == following.alignment == "center"
        and abs(previous_center - following_center) <= page_width * 0.08
        and overlap_ratio >= 0.68
    )
    return (
        aligned_centers
        or (
            left_delta <= max(24.0, page_width * 0.075)
            and (overlap_ratio >= 0.68 or width_ratio >= 0.62)
        )
    )


def _font_compatibility(previous: LayoutFrame, following: LayoutFrame) -> bool:
    return abs(previous.font_size - following.font_size) <= max(
        2.4, min(previous.font_size, following.font_size) * 0.2
    )


def _text_continues(previous: str, following: str) -> bool:
    previous = previous.rstrip()
    following = following.lstrip()
    if not previous or not following:
        return False
    if TOC_ROW_RE.search(previous) or TOC_ROW_RE.search(following):
        return False
    if SENTENCE_END_RE.search(previous):
        return False
    if previous.endswith(("\u00ad", "¬", "-", ",", ";", ":", "—", "–", "(")):
        return True
    if _starts_lower(following):
        return True
    return len(previous) >= 12


def _same_page_continuation(
    previous: LayoutFrame,
    following: LayoutFrame,
    page: LayoutPage,
    promoted_caption_ids: set[str],
) -> bool:
    previous_role = _flow_role(previous)
    following_role = _flow_role(following)
    if previous_role is None or previous_role != following_role:
        return False
    if not _font_compatibility(previous, following):
        return False
    if not _horizontal_compatibility(previous, following, page.width):
        return False
    vertical_gap = following.bbox[1] - previous.bbox[3]
    if vertical_gap < -max(previous.font_size, following.font_size) * 1.5:
        return False
    if vertical_gap > max(
        14.0, max(previous.font_size, following.font_size) * 2.2
    ):
        return False
    mixed_promoted_caption = (
        (previous.id in promoted_caption_ids)
        != (following.id in promoted_caption_ids)
    )
    if mixed_promoted_caption and not (
        previous.text.rstrip().endswith(
            ("\u00ad", "¬", "-", ",", ";", ":", "—", "–", "(")
        )
        or _starts_lower(following.text)
    ):
        return False
    return _text_continues(previous.text, following.text)


def _cross_page_continuation(
    previous: LayoutFrame,
    following: LayoutFrame,
    previous_page: LayoutPage,
    following_page: LayoutPage,
) -> bool:
    previous_role = _flow_role(previous)
    following_role = _flow_role(following)
    if previous_role is None or previous_role != following_role:
        return False
    if previous.bbox[3] < previous_page.height * 0.56:
        return False
    if following.bbox[1] > following_page.height * 0.46:
        return False
    if not _font_compatibility(previous, following):
        return False
    if not _horizontal_compatibility(
        previous, following, min(previous_page.width, following_page.width)
    ):
        return False
    return _text_continues(previous.text, following.text)


def _join_frame_texts(frames: Iterable[LayoutFrame]) -> str:
    result = ""
    for frame in frames:
        text = normalize_ocr_text(frame.text)
        if not text:
            continue
        if not result:
            result = text
            continue
        if result.endswith(("\u00ad", "¬")):
            result = result[:-1] + text
        elif result.endswith("-") and _starts_lower(text):
            result = result[:-1] + text
        else:
            result += " " + text
        result = normalize_ocr_text(result)
    return result.strip()


def _ordered_translatable_frames(layout: LayoutDocument) -> list[LayoutFrame]:
    return [
        frame
        for page in layout.pages
        for frame in page.frames
        if frame.translatable
    ]


def build_scan_semantic_units(
    layout: LayoutDocument, background_image_coverage: float = 0.55
) -> tuple[list[SemanticUnit], ScanLayoutStats]:
    """Build stable paragraph units from OCR blocks on scanned page images."""

    scanned_pages, promoted_caption_ids = _normalize_scan_roles(
        layout, background_image_coverage
    )
    ordered_frames = _ordered_translatable_frames(layout)
    frame_map = layout.frame_map()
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

    for page in layout.pages:
        candidates = [
            frame for frame in page.frames if frame.translatable
        ]
        for previous, following in zip(candidates, candidates[1:]):
            if _same_page_continuation(
                previous, following, page, promoted_caption_ids
            ):
                union(previous.id, following.id)

    for previous_page, following_page in zip(layout.pages, layout.pages[1:]):
        previous_candidates = [
            frame for frame in previous_page.frames if _flow_role(frame) is not None
        ]
        following_candidates = [
            frame for frame in following_page.frames if _flow_role(frame) is not None
        ]
        if not previous_candidates or not following_candidates:
            continue
        previous = previous_candidates[-1]
        following = following_candidates[0]
        if _cross_page_continuation(
            previous, following, previous_page, following_page
        ):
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
                source_sha256=hashlib.sha256(source.encode("utf-8")).hexdigest(),
                word_count=len(
                    re.findall(r"[A-Za-z]+(?:['-][A-Za-z]+)?", source)
                ),
                char_count=len(source),
                crosses_page=len(pages) > 1,
            )
        )

    assigned = [frame_id for unit in units for frame_id in unit.frame_ids]
    expected = [frame.id for frame in ordered_frames]
    if len(assigned) != len(set(assigned)) or set(assigned) != set(expected):
        raise ValueError("Scan unit reconstruction did not preserve one-to-one frame coverage.")

    incomplete_body_units = 0
    for unit in units:
        frames = [frame_map[frame_id] for frame_id in unit.frame_ids]
        if (
            frames
            and all(_flow_role(frame) == "body" for frame in frames)
            and unit.char_count >= 30
            and not SENTENCE_END_RE.search(unit.source_text)
            and not unit.crosses_page
        ):
            incomplete_body_units += 1

    stats = ScanLayoutStats(
        page_count=len(layout.pages),
        scanned_page_count=len(scanned_pages),
        scanned_page_ratio=round(
            len(scanned_pages) / max(1, len(layout.pages)), 4
        ),
        translatable_frame_count=len(ordered_frames),
        semantic_unit_count=len(units),
        joined_frame_count=len(ordered_frames) - len(units),
        multi_frame_unit_count=sum(1 for unit in units if len(unit.frame_ids) > 1),
        cross_page_unit_count=sum(1 for unit in units if unit.crosses_page),
        incomplete_body_unit_count=incomplete_body_units,
        background_image_coverage=background_image_coverage,
    )
    return units, stats


def build_scan_translation_batches(
    units: list[SemanticUnit],
    max_words: int,
    max_chars: int,
    max_units: int,
) -> list[TranslationBatch]:
    """Build bounded batches so OCR paragraphs cannot form huge ID lists."""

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
        if current and (
            len(current) >= max_units
            or words + unit.word_count > max_words
            or chars + unit.char_count > max_chars
        ):
            emit()
        current.append(unit)
        words += unit.word_count
        chars += unit.char_count
    emit()
    return batches


def reconstructed_source_markdown(units: list[SemanticUnit]) -> str:
    parts: list[str] = []
    for unit in units:
        parts.append(f"<!-- unit {unit.id}; pages {','.join(map(str, unit.pages))} -->")
        parts.append(unit.source_text)
    return "\n\n".join(parts).strip() + "\n"
