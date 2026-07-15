#!/usr/bin/env python3
"""Fixed-layout extraction, semantic grouping, composition, and QA for PDF translation."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pymupdf as fitz


LAYOUT_SCHEMA_VERSION = 3
PAGE_NUMBER_RE = re.compile(r"^(?:[-\s]*)?(?:\d{1,4}|[ivxlcdmIVXLCDM]{1,12})(?:[-\s]*)?$")
WORD_RE = re.compile(r"[A-Za-z]+(?:['-][A-Za-z]+)?")
HEADING_RE = re.compile(
    r"^(?:chapter|part|book|section|appendix|contents|references|bibliography)\b",
    re.IGNORECASE,
)
SENTENCE_END_RE = re.compile(r"[.!?。！？][\"'’”»\])}]*$")
WHITESPACE_RE = re.compile(r"\s+")
TOC_LINE_PAGE_RE = re.compile(r"(?:^|\s)(\d{1,4}|[ivxlcdmIVXLCDM]{1,12})\s*$")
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

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "LayoutFrame":
        value = dict(value)
        value["bbox"] = tuple(float(item) for item in value["bbox"])
        value["line_bboxes"] = [
            tuple(float(item) for item in bbox) for bbox in value.get("line_bboxes", [])
        ]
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


def extract_layout(pdf_path: Path) -> LayoutDocument:
    pages: list[LayoutPage] = []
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
                sizes = [float(span.get("size") or median_size) for span in spans]
                font_size = float(np.median(sizes)) if sizes else median_size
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
                    )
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
        if frame.translatable and frame.role == "body" and frame.image_overlap < 0.2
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


def _fitz_alignment(name: str) -> int:
    # Translated CJK text is deliberately left-aligned. Source-PDF bounding boxes
    # are often centered around a page even when their individual rows are not,
    # which previously caused TOC entries and body paragraphs to be centered.
    _ = name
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
        return {"color": (1.0, 1.0, 1.0), "complex": False, "variation": 0.0}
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
    median = np.median(border_pixels, axis=0)
    deviations = np.abs(border_pixels.astype(np.float32) - median)
    variation = float(np.percentile(deviations, 75))
    color = tuple(float(value / 255.0) for value in median)
    return {
        "color": color,
        "complex": variation > 18.0 or frame.image_overlap > 0.01,
        "variation": round(variation, 3),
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
        align=_fitz_alignment(frame.alignment),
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
    ) >= -0.05:
        return len(text)
    low = 0
    high = len(text)
    while low + 1 < high:
        midpoint = (low + high) // 2
        candidate = text[:midpoint].rstrip()
        if candidate and _trial_textbox(
            page, rect, candidate, frame, font_size, font_name, font_file, line_height
        ) >= -0.05:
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
        if has_contents_heading or numbered_rows >= 3:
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
    shape = page.new_shape()
    result = shape.insert_textbox(
        fitz.Rect(segment["rect"]),
        segment["text"],
        fontname=font_name,
        fontfile=font_file,
        fontsize=float(segment["font_size"]),
        lineheight=line_height,
        color=_rgb_from_pdf_color(frame.color),
        align=_fitz_alignment(frame.alignment),
        rotate=frame.rotation,
    )
    if result < -0.05:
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
    min_font_ratio: float = 0.72,
    line_height: float = 1.18,
    complex_background_policy: str = "skip",
) -> dict[str, Any]:
    if complex_background_policy not in {"skip", "fill"}:
        raise LayoutError("complex_background_policy must be 'skip' or 'fill'.")
    frame_map = layout.frame_map()
    resolved_font = resolve_cjk_font(font_path)
    font_name = "layout-cjk"
    font_file = str(resolved_font)
    toc_pages = _toc_pages(layout)
    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    issues: list[dict[str, Any]] = []
    render_plans: list[dict[str, Any]] = []
    replaced_frames: set[str] = set()

    with fitz.open(input_pdf) as document:
        saved_links = _capture_links(document)
        backgrounds = {
            frame.id: _background_sample(document[frame.page - 1], frame)
            for unit in units
            for frame in (frame_map[frame_id] for frame_id in unit.frame_ids)
        }

        for unit in units:
            translation = (translations.get(unit.id) or "").strip()
            frames = [frame_map[frame_id] for frame_id in unit.frame_ids]
            if not translation:
                issues.append({"unit_id": unit.id, "type": "missing_translation", "pages": unit.pages})
                continue
            complex_frames = [
                frame.id for frame in frames if backgrounds[frame.id]["complex"]
            ]
            if complex_frames and complex_background_policy == "skip":
                issues.append(
                    {
                        "unit_id": unit.id,
                        "type": "complex_background_skipped",
                        "pages": unit.pages,
                        "frame_ids": complex_frames,
                    }
                )
                continue
            toc_fit = _fit_toc_unit(
                document,
                frames,
                translation,
                toc_pages,
                min_font_size,
                min_font_ratio,
                font_name,
                font_file,
                line_height,
            )
            if toc_fit is None:
                segments, scale, remaining = _fit_linked_frames(
                    document,
                    frames,
                    translation,
                    min_font_size,
                    min_font_ratio,
                    font_name,
                    font_file,
                    line_height,
                )
            else:
                segments, scale, remaining = toc_fit
            if remaining:
                issues.append(
                    {
                        "unit_id": unit.id,
                        "type": "overflow",
                        "pages": unit.pages,
                        "remaining_characters": len(remaining),
                        "remaining_preview": remaining[:160],
                        "minimum_scale": round(scale, 4),
                    }
                )
                continue
            render_plans.append(
                {
                    "unit_id": unit.id,
                    "pages": unit.pages,
                    "scale": round(scale, 4),
                    "segments": segments,
                }
            )
            replaced_frames.update(unit.frame_ids)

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
                    line_height,
                )

        _restore_links(document, saved_links)
        document.subset_fonts(fallback=True)
        document.save(output_pdf, garbage=4, deflate=True, clean=True)

    structural = validate_preserved_output(layout, input_pdf, output_pdf)
    report = {
        "schema_version": LAYOUT_SCHEMA_VERSION,
        "input_pdf": str(input_pdf),
        "output_pdf": str(output_pdf),
        "unit_count": len(units),
        "translated_units": len(render_plans),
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
        "font": str(resolved_font),
        "issues": issues,
        "issue_count": len(issues),
        "structural": structural,
        "render_plans": render_plans,
    }
    return report
