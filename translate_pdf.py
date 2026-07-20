#!/usr/bin/env python3
"""Translate an English PDF book into Simplified Chinese with DeepSeek.

The pipeline is intentionally file-based:
1. Extract text from the PDF.
2. Clean repeated headers, footers, and page numbers.
3. Split into resumable chunks.
4. Translate each chunk through the DeepSeek OpenAI-compatible API.
5. Combine translated chunks into Markdown and a simple Chinese PDF.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import html
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import pdfplumber
from reportlab.lib.colors import HexColor
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

from preserve_layout import (
    CitationGroup,
    LAYOUT_SCHEMA_VERSION,
    LayoutError,
    SemanticUnit,
    TranslationBatch,
    build_citation_groups,
    build_semantic_units,
    build_translation_batches,
    compose_preserved_pdf,
    extract_layout,
    pre_subset_layout_font,
    save_citation_artifacts,
    save_layout_artifacts,
    select_context_after,
    select_context_before,
    source_markdown,
    translated_markdown,
)


PRICE_PER_MILLION_TOKENS = {
    "deepseek-v4-flash": {
        "input_cache_hit": 0.0028,
        "input_cache_miss": 0.14,
        "output": 0.28,
    },
    "deepseek-v4-pro": {
        "input_cache_hit": 0.003625,
        "input_cache_miss": 0.435,
        "output": 0.87,
    },
}

MODEL_ALIASES = {
    "deepseek-chat": "deepseek-v4-flash",
    "deepseek-reasoner": "deepseek-v4-flash",
}

DEFAULT_SYSTEM_PROMPT = """You are a professional English-to-Simplified-Chinese book translator.
Translate faithfully and naturally into Simplified Chinese.
Preserve Markdown structure, paragraph breaks, headings, footnote markers, and HTML page markers such as <!-- page 12 -->.
Do not summarize, omit, explain, or add commentary.
Return only the Chinese translation."""

DEFAULT_MODEL = "deepseek-v4-flash"
DEFAULT_BASE_URL = "https://api.deepseek.com"
LAYOUT_PROMPT_VERSION = "layout-v2-sliding-window"
CITATION_PROMPT_VERSION = "citation-v1-protected-hybrid"

PAGE_MARKER_RE = re.compile(r"^<!--\s*page\s+(\d+)\s*-->$")
ENGLISH_WORD_RE = re.compile(r"[A-Za-z]+(?:['-][A-Za-z]+)?")
PAGE_NUMBER_RE = re.compile(r"^(?:[-\s]*)?(?:\d{1,4}|[ivxlcdmIVXLCDM]{1,12})(?:[-\s]*)?$")
WHITESPACE_RE = re.compile(r"\s+")
PROTECTED_TOKEN_RE = re.compile(r"⟦P\d{4}⟧")
CITATION_URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)

CJK_FONT_CANDIDATES = [
    ("/System/Library/Fonts/Hiragino Sans GB.ttc", 0),
    ("/System/Library/Fonts/STHeiti Medium.ttc", 0),
    ("/System/Library/Fonts/STHeiti Light.ttc", 0),
    ("/System/Library/Fonts/PingFang.ttc", 0),
    ("/Library/Fonts/Arial Unicode.ttf", 0),
    ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 0),
    ("/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc", 0),
    ("/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc", 0),
    ("/usr/share/fonts/opentype/adobe-source-han-sans/SourceHanSansSC-Regular.otf", 0),
]


@dataclasses.dataclass(frozen=True)
class Chunk:
    index: int
    text: str
    word_count: int
    char_count: int
    sha256: str


@dataclasses.dataclass(frozen=True)
class PreparedCitation:
    group: CitationGroup
    protected_source: str
    protected_tokens: dict[str, str]
    parse_fallbacks: int


class PipelineError(RuntimeError):
    pass


def load_dotenv(path: Path) -> None:
    if not path.exists():
        return

    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            raise PipelineError(f"Invalid .env line {line_number}: expected KEY=value")

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            raise PipelineError(f"Invalid .env line {line_number}: empty key")

        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        os.environ.setdefault(key, value)


def normalize_line(line: str) -> str:
    line = line.replace("\u00a0", " ")
    line = line.replace("\ufeff", "")
    return WHITESPACE_RE.sub(" ", line).strip()


def fingerprint_line(line: str) -> str:
    line = normalize_line(line).lower()
    line = re.sub(r"\d+", "#", line)
    return line.strip(" -_.:;|")


def is_probable_page_number(line: str) -> bool:
    normalized = normalize_line(line)
    return bool(PAGE_NUMBER_RE.match(normalized))


def count_english_words(text: str) -> int:
    return len(ENGLISH_WORD_RE.findall(text))


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def estimate_source_tokens(text: str) -> int:
    english_chars = sum(1 for ch in text if ord(ch) < 128)
    non_ascii_chars = len(text) - english_chars
    return round(english_chars * 0.3 + non_ascii_chars * 0.6)


def estimate_chinese_output_tokens(source_text: str) -> int:
    # Chinese book translations often land near 0.9-1.2 output tokens per
    # English source word. Use 1.0 as a conservative midpoint for planning.
    return count_english_words(source_text)


def pricing_model_name(model: str) -> str | None:
    if model in PRICE_PER_MILLION_TOKENS:
        return model
    alias = MODEL_ALIASES.get(model)
    if alias in PRICE_PER_MILLION_TOKENS:
        return alias
    return None


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float | None:
    model_for_price = pricing_model_name(model)
    if not model_for_price:
        return None
    price = PRICE_PER_MILLION_TOKENS[model_for_price]
    return (
        input_tokens / 1_000_000 * price["input_cache_miss"]
        + output_tokens / 1_000_000 * price["output"]
    )


def actual_cost_usd(model: str, usage: dict[str, Any]) -> float | None:
    model_for_price = pricing_model_name(model)
    if not model_for_price:
        return None

    price = PRICE_PER_MILLION_TOKENS[model_for_price]
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or 0)
    cache_hit = int(usage.get("prompt_cache_hit_tokens") or 0)
    cache_miss = int(usage.get("prompt_cache_miss_tokens") or 0)

    if not cache_hit and not cache_miss:
        cache_miss = prompt_tokens
    elif cache_hit + cache_miss < prompt_tokens:
        cache_miss += prompt_tokens - cache_hit - cache_miss

    return (
        cache_hit / 1_000_000 * price["input_cache_hit"]
        + cache_miss / 1_000_000 * price["input_cache_miss"]
        + completion_tokens / 1_000_000 * price["output"]
    )


def read_glossary(path: Path | None) -> str:
    if not path:
        return ""
    if not path.exists():
        raise PipelineError(f"Glossary file not found: {path}")
    return path.read_text(encoding="utf-8").strip()


def extract_pdf_to_markdown(pdf_path: Path, drop_repeated_lines: bool = True) -> str:
    pages: list[list[str]] = []

    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text(x_tolerance=1, y_tolerance=3) or ""
            pages.append([normalize_line(line) for line in text.splitlines()])

    if not pages:
        raise PipelineError(f"No pages found in PDF: {pdf_path}")

    repeated: set[str] = set()
    if drop_repeated_lines and len(pages) >= 6:
        counts: dict[str, int] = {}
        for lines in pages:
            seen_on_page: set[str] = set()
            for line in lines:
                fp = fingerprint_line(line)
                if 5 <= len(fp) <= 100:
                    seen_on_page.add(fp)
            for fp in seen_on_page:
                counts[fp] = counts.get(fp, 0) + 1

        threshold = max(4, int(len(pages) * 0.35))
        repeated = {fp for fp, count in counts.items() if count >= threshold}

    markdown_parts: list[str] = []
    extracted_chars = 0
    for page_number, lines in enumerate(pages, start=1):
        cleaned_lines = []
        for line in lines:
            if not line:
                continue
            fp = fingerprint_line(line)
            if is_probable_page_number(line):
                continue
            if fp in repeated:
                continue
            cleaned_lines.append(line)

        paragraphs = lines_to_paragraphs(cleaned_lines)
        if paragraphs:
            markdown_parts.append(f"<!-- page {page_number} -->")
            markdown_parts.extend(paragraphs)
            extracted_chars += sum(len(paragraph) for paragraph in paragraphs)

    min_expected_chars = max(80, len(pages) * 20)
    if extracted_chars < min_expected_chars:
        raise PipelineError(
            "Very little text was extracted. This is probably a scanned PDF. "
            "Run OCR first, for example: ocrmypdf -l eng input.pdf input_ocr.pdf"
        )

    return "\n\n".join(markdown_parts).strip() + "\n"


def lines_to_paragraphs(lines: list[str]) -> list[str]:
    if not lines:
        return []

    lengths = sorted(len(line) for line in lines if len(line) >= 20)
    body_width = lengths[len(lengths) // 2] if lengths else 80
    short_final_line = max(35, int(body_width * 0.55))

    paragraphs: list[str] = []
    current = ""
    previous_line = ""

    def flush() -> None:
        nonlocal current
        if current.strip():
            paragraphs.append(current.strip())
        current = ""

    for line in lines:
        if not current:
            current = line
            previous_line = line
            continue

        if current.endswith("-") and not current.endswith(" -"):
            current = current[:-1] + line
        elif should_start_new_paragraph(previous_line, line, short_final_line):
            flush()
            current = line
        else:
            current += " " + line
        previous_line = line

    flush()
    return paragraphs


def should_start_new_paragraph(previous_line: str, line: str, short_final_line: int) -> bool:
    if PAGE_MARKER_RE.match(line):
        return True
    if re.match(r"^(chapter|part|book|section)\s+[\divxlcdm]+", line, re.IGNORECASE):
        return True
    if re.match(r"^\d+(?:\.\d+)*\s+\S+", line):
        return True
    if re.match(r"^[-*•]\s+", line):
        return True
    if len(previous_line) <= short_final_line and re.match(r"^[A-Z\"'(\[]", line):
        return True
    return False


def split_large_paragraph(paragraph: str, max_words: int) -> list[str]:
    sentences = re.split(r"(?<=[.!?。！？])\s+", paragraph)
    pieces: list[str] = []
    current: list[str] = []
    words = 0

    for sentence in sentences:
        sentence_words = count_english_words(sentence)
        if current and words + sentence_words > max_words:
            pieces.append(" ".join(current).strip())
            current = []
            words = 0
        current.append(sentence)
        words += sentence_words

    if current:
        pieces.append(" ".join(current).strip())

    return [piece for piece in pieces if piece]


def chunk_markdown(markdown: str, max_words: int, max_chars: int) -> list[Chunk]:
    raw_blocks = [block.strip() for block in re.split(r"\n{2,}", markdown) if block.strip()]
    blocks: list[str] = []

    for block in raw_blocks:
        if count_english_words(block) > max_words or len(block) > max_chars:
            blocks.extend(split_large_paragraph(block, max_words))
        else:
            blocks.append(block)

    chunks: list[Chunk] = []
    current: list[str] = []
    current_words = 0
    current_chars = 0

    def emit() -> None:
        nonlocal current, current_words, current_chars
        if not current:
            return
        text = "\n\n".join(current).strip() + "\n"
        chunks.append(
            Chunk(
                index=len(chunks) + 1,
                text=text,
                word_count=count_english_words(text),
                char_count=len(text),
                sha256=sha256_text(text),
            )
        )
        current = []
        current_words = 0
        current_chars = 0

    for block in blocks:
        block_words = count_english_words(block)
        block_chars = len(block)
        would_exceed_words = current and current_words + block_words > max_words
        would_exceed_chars = current and current_chars + block_chars > max_chars
        if would_exceed_words or would_exceed_chars:
            emit()

        current.append(block)
        current_words += block_words
        current_chars += block_chars

    emit()
    return chunks


def prepare_output_dir(out_dir: Path, pdf_path: Path, chunks: list[Chunk], args: argparse.Namespace) -> None:
    source_dir = out_dir / "chunks" / "source"
    translation_dir = out_dir / "chunks" / "zh"
    source_dir.mkdir(parents=True, exist_ok=True)
    translation_dir.mkdir(parents=True, exist_ok=True)

    for chunk in chunks:
        source_path = source_dir / f"{chunk.index:04d}.en.md"
        metadata_path = source_dir / f"{chunk.index:04d}.json"
        source_path.write_text(chunk.text, encoding="utf-8")
        metadata_path.write_text(
            json.dumps(dataclasses.asdict(chunk), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    manifest = {
        "input_pdf": str(pdf_path),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "max_words": args.max_words,
        "max_chars": args.max_chars,
        "chunk_count": len(chunks),
        "source_words": sum(chunk.word_count for chunk in chunks),
        "source_chars": sum(chunk.char_count for chunk in chunks),
        "drop_repeated_lines": not args.keep_repeated_lines,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


class DeepSeekClient:
    def __init__(self, api_key: str, base_url: str, timeout: int, retries: int) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.retries = retries

    def chat_completion(self, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.base_url}/chat/completions"
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=body,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            method="POST",
        )

        last_error: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    return json.loads(response.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                details = exc.read().decode("utf-8", errors="replace")
                last_error = PipelineError(f"DeepSeek API HTTP {exc.code}: {details}")
                if exc.code not in {408, 409, 429, 500, 502, 503, 504}:
                    break
            except (urllib.error.URLError, TimeoutError) as exc:
                last_error = exc

            if attempt < self.retries:
                time.sleep(min(60, 2**attempt))

        raise PipelineError(str(last_error) if last_error else "DeepSeek API request failed")


def build_messages(chunk: Chunk, glossary: str, prompt_path: Path | None) -> list[dict[str, str]]:
    system_prompt = DEFAULT_SYSTEM_PROMPT
    if prompt_path:
        if not prompt_path.exists():
            raise PipelineError(f"Prompt file not found: {prompt_path}")
        system_prompt = prompt_path.read_text(encoding="utf-8").strip()

    glossary_section = glossary or "(none)"
    user_prompt = (
        f"Glossary and style notes:\n{glossary_section}\n\n"
        f"Translate this chunk. Chunk id: {chunk.index:04d}. "
        "Keep every page marker exactly as-is.\n\n"
        f"{chunk.text}"
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def translate_chunk(
    client: DeepSeekClient,
    chunk: Chunk,
    glossary: str,
    args: argparse.Namespace,
) -> tuple[str, dict[str, Any], float | None]:
    if args.mock:
        translated = f"【模拟翻译：第 {chunk.index} 块】\n\n{chunk.text}"
        usage = {
            "prompt_tokens": estimate_source_tokens(chunk.text),
            "completion_tokens": estimate_chinese_output_tokens(chunk.text),
        }
        return translated, usage, estimate_cost_usd(args.model, usage["prompt_tokens"], usage["completion_tokens"])

    payload: dict[str, Any] = {
        "model": args.model,
        "messages": build_messages(chunk, glossary, args.prompt),
    }

    if args.thinking:
        payload["thinking"] = {"type": "enabled"}
        payload["reasoning_effort"] = "high"
    else:
        payload["thinking"] = {"type": "disabled"}
        payload["temperature"] = args.temperature

    response = client.chat_completion(payload)
    choices = response.get("choices") or []
    if not choices:
        raise PipelineError(f"DeepSeek response has no choices for chunk {chunk.index:04d}")

    message = choices[0].get("message") or {}
    translated = (message.get("content") or "").strip()
    if not translated:
        raise PipelineError(f"DeepSeek returned empty content for chunk {chunk.index:04d}")

    usage = response.get("usage") or {}
    return translated + "\n", usage, actual_cost_usd(args.model, usage)


def existing_translation_is_current(translation_meta_path: Path, chunk: Chunk) -> bool:
    if not translation_meta_path.exists():
        return False
    try:
        metadata = json.loads(translation_meta_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False
    return metadata.get("source_sha256") == chunk.sha256


def translate_chunks(chunks: list[Chunk], out_dir: Path, glossary: str, args: argparse.Namespace) -> None:
    api_key = args.api_key or os.environ.get("DEEPSEEK_API_KEY")
    if not api_key and not args.mock and not args.estimate_only:
        raise PipelineError("Set DEEPSEEK_API_KEY or pass --api-key.")

    client = None
    if api_key:
        client = DeepSeekClient(
            api_key=api_key,
            base_url=args.base_url,
            timeout=args.timeout,
            retries=args.retries,
        )

    translation_dir = out_dir / "chunks" / "zh"
    total_cost = 0.0
    total_prompt_tokens = 0
    total_completion_tokens = 0
    completed = 0

    for chunk in chunks:
        translation_path = translation_dir / f"{chunk.index:04d}.zh.md"
        translation_meta_path = translation_dir / f"{chunk.index:04d}.json"
        if (
            translation_path.exists()
            and existing_translation_is_current(translation_meta_path, chunk)
            and not args.force
        ):
            print(f"skip {chunk.index:04d}/{len(chunks):04d}: already translated")
            completed += 1
            continue

        assert client is not None or args.mock
        print(
            f"translate {chunk.index:04d}/{len(chunks):04d}: "
            f"{chunk.word_count} words, {chunk.char_count} chars"
        )
        translated, usage, cost = translate_chunk(client, chunk, glossary, args)  # type: ignore[arg-type]

        translation_path.write_text(translated, encoding="utf-8")
        metadata = {
            "chunk": chunk.index,
            "source_sha256": chunk.sha256,
            "translated_at": datetime.now(timezone.utc).isoformat(),
            "model": args.model,
            "usage": usage,
            "estimated_or_actual_cost_usd": cost,
        }
        translation_meta_path.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

        total_prompt_tokens += int(usage.get("prompt_tokens") or 0)
        total_completion_tokens += int(usage.get("completion_tokens") or 0)
        if cost:
            total_cost += cost
        completed += 1

    summary = summarize_usage(out_dir, args.model, chunks)
    print(
        "translation summary: "
        f"{completed}/{len(chunks)} chunks complete, "
        f"{summary['prompt_tokens']} input tokens, "
        f"{summary['completion_tokens']} output tokens, "
        f"${summary['cost_usd']:.6f} estimated/actual cost"
    )


def summarize_usage(out_dir: Path, model: str, chunks: list[Chunk] | None = None) -> dict[str, Any]:
    prompt_tokens = 0
    completion_tokens = 0
    cost = 0.0
    files = sorted((out_dir / "chunks" / "zh").glob("*.json"))
    current_sources = {chunk.index: chunk.sha256 for chunk in chunks or []}

    for path in files:
        metadata = json.loads(path.read_text(encoding="utf-8"))
        if current_sources:
            chunk_index = int(metadata.get("chunk") or 0)
            if current_sources.get(chunk_index) != metadata.get("source_sha256"):
                continue
        usage = metadata.get("usage") or {}
        prompt_tokens += int(usage.get("prompt_tokens") or 0)
        completion_tokens += int(usage.get("completion_tokens") or 0)
        item_cost = metadata.get("estimated_or_actual_cost_usd")
        if item_cost is None:
            item_cost = actual_cost_usd(model, usage)
        cost += float(item_cost or 0)

    summary = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cost_usd": cost,
        "chunk_metadata_files": len(files),
    }
    (out_dir / "usage_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def combine_translations(out_dir: Path, chunks: list[Chunk]) -> Path:
    translation_dir = out_dir / "chunks" / "zh"
    missing = [
        f"{chunk.index:04d}.zh.md"
        for chunk in chunks
        if not (translation_dir / f"{chunk.index:04d}.zh.md").exists()
    ]
    if missing:
        raise PipelineError(f"Missing translated chunks: {', '.join(missing[:8])}")

    combined_parts = [
        (translation_dir / f"{chunk.index:04d}.zh.md").read_text(encoding="utf-8").strip()
        for chunk in chunks
    ]
    output_path = out_dir / "book.zh.md"
    output_path.write_text("\n\n".join(combined_parts).strip() + "\n", encoding="utf-8")
    return output_path


def register_chinese_font() -> str:
    env_font = os.environ.get("PDF_CJK_FONT")
    candidates = [(env_font, 0)] if env_font else []
    candidates.extend(CJK_FONT_CANDIDATES)

    for font_path, subfont_index in candidates:
        if not font_path:
            continue
        path = Path(font_path)
        if not path.exists():
            continue
        try:
            font_name = "EmbeddedCJK"
            pdfmetrics.registerFont(TTFont(font_name, str(path), subfontIndex=subfont_index))
            return font_name
        except Exception:
            continue

    font_name = "STSong-Light"
    try:
        pdfmetrics.registerFont(UnicodeCIDFont(font_name))
        return font_name
    except Exception as exc:  # pragma: no cover - depends on local ReportLab install
        raise PipelineError(f"Could not register Chinese PDF font {font_name}: {exc}") from exc


def markdown_to_pdf(markdown_path: Path, pdf_path: Path) -> None:
    font_name = register_chinese_font()
    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=A4,
        rightMargin=22 * mm,
        leftMargin=22 * mm,
        topMargin=20 * mm,
        bottomMargin=20 * mm,
        title=pdf_path.stem,
    )

    normal = ParagraphStyle(
        "ChineseBody",
        fontName=font_name,
        fontSize=11,
        leading=18,
        alignment=TA_LEFT,
        firstLineIndent=7 * mm,
        spaceAfter=4,
    )
    heading1 = ParagraphStyle(
        "ChineseHeading1",
        parent=normal,
        fontName=font_name,
        fontSize=20,
        leading=28,
        alignment=TA_CENTER,
        firstLineIndent=0,
        spaceBefore=14,
        spaceAfter=12,
    )
    heading2 = ParagraphStyle(
        "ChineseHeading2",
        parent=normal,
        fontName=font_name,
        fontSize=15,
        leading=22,
        firstLineIndent=0,
        spaceBefore=10,
        spaceAfter=8,
    )
    page_marker_style = ParagraphStyle(
        "PageMarker",
        parent=normal,
        fontName=font_name,
        fontSize=8,
        leading=10,
        firstLineIndent=0,
        textColor=HexColor("#666666"),
        spaceBefore=4,
        spaceAfter=4,
    )

    story = []
    markdown = markdown_path.read_text(encoding="utf-8")
    blocks = [block.strip() for block in re.split(r"\n{2,}", markdown) if block.strip()]

    for block in blocks:
        marker = PAGE_MARKER_RE.match(block)
        if marker:
            story.append(Paragraph(f"Page {marker.group(1)}", page_marker_style))
            continue

        if block.strip() == r"\pagebreak":
            story.append(PageBreak())
            continue

        if block.startswith("# "):
            story.append(Paragraph(inline_markdown_to_reportlab(block[2:].strip()), heading1))
        elif block.startswith("## "):
            story.append(Paragraph(inline_markdown_to_reportlab(block[3:].strip()), heading2))
        elif block.startswith("### "):
            story.append(Paragraph(inline_markdown_to_reportlab(block[4:].strip()), heading2))
        else:
            story.append(Paragraph(inline_markdown_to_reportlab(block), normal))
        story.append(Spacer(1, 2 * mm))

    def draw_footer(canvas: Any, document: SimpleDocTemplate) -> None:
        canvas.saveState()
        canvas.setFont(font_name, 8)
        canvas.setFillColor(HexColor("#666666"))
        canvas.drawCentredString(A4[0] / 2, 10 * mm, str(document.page))
        canvas.restoreState()

    doc.build(story, onFirstPage=draw_footer, onLaterPages=draw_footer)


def inline_markdown_to_reportlab(text: str) -> str:
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    text = re.sub(r"\*(.+?)\*", r"\1", text)
    text = html.escape(text)
    text = text.replace("\n", "<br/>")
    return text


def _layout_system_prompt(prompt_path: Path | None) -> str:
    if prompt_path:
        if not prompt_path.exists():
            raise PipelineError(f"Prompt file not found: {prompt_path}")
        base = prompt_path.read_text(encoding="utf-8").strip()
    else:
        base = DEFAULT_SYSTEM_PROMPT
    return (
        base
        + "\n\nYou are translating fixed-layout semantic units. "
        "The before and after windows are read-only context. "
        "Translate every target unit exactly once and return strict JSON only, with this shape: "
        '{"translations":[{"id":"u00001","text":"Chinese translation"}]}. '
        "Preserve target IDs, paragraph meaning, names, terminology, footnote markers, and continuity. "
        "Do not return Markdown fences or context translations."
    )


def _layout_batch_messages(
    batch: TranslationBatch,
    unit_map: dict[str, SemanticUnit],
    before: list[dict[str, str]],
    after: list[dict[str, str]],
    glossary: str,
    prompt_path: Path | None,
) -> list[dict[str, str]]:
    target = [
        {
            "id": unit_id,
            "pages": unit_map[unit_id].pages,
            "source": unit_map[unit_id].source_text,
        }
        for unit_id in batch.unit_ids
    ]
    payload = {
        "glossary_and_style": glossary or "(none)",
        "context_before": before,
        "target_units": target,
        "context_after": after,
    }
    return [
        {"role": "system", "content": _layout_system_prompt(prompt_path)},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]


def _protect_citation_group(
    group: CitationGroup,
    frame_map: dict[str, Any],
    policy: str,
) -> PreparedCitation:
    tokens: dict[str, str] = {}
    fallback_count = 0

    def protect(value: str) -> str:
        token = f"⟦P{len(tokens):04d}⟧"
        tokens[token] = value
        return token

    def protect_pattern(text: str, pattern: re.Pattern[str]) -> str:
        return pattern.sub(lambda match: protect(match.group(0)), text)

    protected_lines: list[str] = []
    for frame_id in group.frame_ids:
        frame = frame_map[frame_id]
        source = frame.text.strip()
        if not source:
            continue
        if policy == "preserve":
            protected_lines.append(protect(source))
            fallback_count += 1
            continue

        citation_evidence = bool(
            re.search(r"\b(?:18|19|20)\d{2}\b", source)
            or re.search(r"\b(?:doi|isbn|vol\.|pp?\.)\b", source, re.IGNORECASE)
            or CITATION_URL_RE.search(source)
            or any(span.flags & 2 for span in frame.spans)
        )
        leading_reference = bool(re.match(r"^\s*[-*•]\s+", source))
        leading_footnote = re.match(r"^\s*\d{1,3}\s+", source)

        if policy == "hybrid" and group.role == "reference" and not leading_reference:
            protected_lines.append(protect(source))
            fallback_count += 1
            continue

        if policy == "hybrid" and group.role == "footnote" and citation_evidence:
            if not leading_footnote:
                protected_lines.append(protect(source))
                fallback_count += 1
                continue

        working = source
        if policy == "hybrid":
            boundary_candidates: list[int] = []
            quote_positions = [
                position
                for marker in ('“', '"')
                if (position := working.find(marker)) > 1
            ]
            boundary_candidates.extend(quote_positions)
            for span in frame.spans:
                if not (span.flags & 2) or not span.text.strip():
                    continue
                position = working.find(span.text.strip())
                if position > 1:
                    boundary_candidates.append(position)
            if boundary_candidates:
                boundary = min(boundary_candidates)
                prefix = working[:boundary]
                working = protect(prefix) + working[boundary:]
            elif leading_reference:
                author_match = re.match(
                    r"^(\s*[-*•]\s+[^,]{2,80},\s*[^,]{1,80},\s*)",
                    working,
                )
                if author_match:
                    working = protect(author_match.group(1)) + working[author_match.end() :]
                else:
                    protected_lines.append(protect(source))
                    fallback_count += 1
                    continue
            elif leading_footnote:
                marker_text = leading_footnote.group(0)
                working = protect(marker_text) + working[leading_footnote.end() :]

            for span in frame.spans:
                value = span.text.strip()
                if not value or not (span.flags & 2) or value not in working:
                    continue
                position = working.find(value)
                before = working[max(0, position - 18) : position]
                after = working[position + len(value) : position + len(value) + 35]
                if re.search(r"[\"”’']\s*,?\s*$", before) and re.search(
                    r"\d|\(", after
                ):
                    working = working.replace(value, protect(value), 1)

        working = protect_pattern(working, CITATION_URL_RE)
        working = protect_pattern(
            working,
            re.compile(r"\b(?:doi:\s*)?10\.\d{4,9}/\S+", re.IGNORECASE),
        )
        working = protect_pattern(
            working,
            re.compile(r"\([^()]*\b(?:18|19|20)\d{2}\b[^()]*\)"),
        )
        working = protect_pattern(
            working,
            re.compile(r"\bpp?\.\s*\d+(?:\s*[-–]\s*\d+)?", re.IGNORECASE),
        )
        working = protect_pattern(
            working,
            re.compile(r"\b\d+\s*[-–]\s*\d+\b"),
        )
        working = protect_pattern(
            working,
            re.compile(r"\b(?:18|19|20)\d{2}\b"),
        )
        protected_lines.append(working)

    protected_source = "\n".join(protected_lines)
    return PreparedCitation(
        group=group,
        protected_source=protected_source,
        protected_tokens=tokens,
        parse_fallbacks=fallback_count,
    )


def _restore_protected_tokens(text: str, tokens: dict[str, str]) -> str:
    restored = text
    for token, value in tokens.items():
        restored = restored.replace(token, value)
    return restored


def _protected_tokens_are_valid(text: str, tokens: dict[str, str]) -> bool:
    present = PROTECTED_TOKEN_RE.findall(text)
    return (
        set(present) == set(tokens)
        and len(present) == len(tokens)
        and all(text.count(token) == 1 for token in tokens)
    )


def _citation_system_prompt(policy: str) -> str:
    policy_instruction = {
        "hybrid": (
            "Translate titles and explanatory prose into Simplified Chinese. "
            "Authors, journals, publication data, years, page ranges, URLs, and citation "
            "markers have been replaced by protected tokens."
        ),
        "translate": (
            "Translate the citation text naturally into Simplified Chinese while retaining "
            "protected numeric and URL tokens."
        ),
        "preserve": "Return the protected source exactly.",
    }[policy]
    return (
        "You are translating fixed-layout academic citations and footnotes. "
        + policy_instruction
        + " Copy every token shaped like ⟦P0000⟧ exactly once and unchanged. "
        "Preserve line breaks, leading hyphens, and reference order. "
        "Return strict JSON only with this shape: "
        '{"translations":[{"id":"c0001-reference","text":"translation"}]}. '
        "Return every requested ID exactly once and no commentary."
    )


def _citation_batch_messages(
    target_ids: list[str],
    prepared_map: dict[str, PreparedCitation],
    glossary: str,
    policy: str,
) -> list[dict[str, str]]:
    target = [
        {
            "id": group_id,
            "page": prepared_map[group_id].group.page,
            "role": prepared_map[group_id].group.role,
            "source": prepared_map[group_id].protected_source,
        }
        for group_id in target_ids
    ]
    return [
        {"role": "system", "content": _citation_system_prompt(policy)},
        {
            "role": "user",
            "content": json.dumps(
                {"glossary_and_style": glossary or "(none)", "target_units": target},
                ensure_ascii=False,
            ),
        },
    ]


def _parse_layout_translations(
    content: str,
    expected_ids: list[str],
    *,
    allow_partial: bool = False,
    ignore_unexpected: bool = False,
) -> dict[str, str]:
    cleaned = content.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start < 0 or end <= start:
            raise PipelineError("Layout translation response is not valid JSON.")
        try:
            payload = json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError as exc:
            raise PipelineError(f"Layout translation response is not valid JSON: {exc}") from exc

    raw = payload.get("translations") if isinstance(payload, dict) else None
    translations: dict[str, str] = {}
    if isinstance(raw, dict):
        translations = {str(key): str(value).strip() for key, value in raw.items()}
    elif isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict) and item.get("id") and item.get("text"):
                translations[str(item["id"])] = str(item["text"]).strip()
    unexpected = sorted(set(translations) - set(expected_ids))
    if unexpected and not ignore_unexpected:
        raise PipelineError(
            "Layout translation response included non-target IDs: " + ", ".join(unexpected[:8])
        )
    translations = {
        unit_id: translations[unit_id]
        for unit_id in expected_ids
        if translations.get(unit_id)
    }
    missing = [unit_id for unit_id in expected_ids if unit_id not in translations]
    if missing and not allow_partial:
        raise PipelineError(
            "Layout translation response omitted target IDs: " + ", ".join(missing[:8])
        )
    return translations


def _add_usage(total: dict[str, int], usage: dict[str, Any]) -> None:
    for key in (
        "prompt_tokens",
        "completion_tokens",
        "prompt_cache_hit_tokens",
        "prompt_cache_miss_tokens",
    ):
        total[key] = total.get(key, 0) + int(usage.get(key) or 0)


def _request_layout_units(
    client: DeepSeekClient,
    batch_index: int,
    unit_ids: list[str],
    unit_map: dict[str, SemanticUnit],
    before: list[dict[str, str]],
    after: list[dict[str, str]],
    glossary: str,
    args: argparse.Namespace,
) -> tuple[dict[str, str], dict[str, Any], float | None, str | None]:
    request_batch = TranslationBatch(
        index=batch_index,
        unit_ids=unit_ids,
        word_count=sum(unit_map[unit_id].word_count for unit_id in unit_ids),
        char_count=sum(unit_map[unit_id].char_count for unit_id in unit_ids),
    )
    messages = _layout_batch_messages(
        request_batch, unit_map, before, after, glossary, args.prompt
    )
    request_payload: dict[str, Any] = {"model": args.model, "messages": messages}
    if args.thinking:
        request_payload["thinking"] = {"type": "enabled"}
        request_payload["reasoning_effort"] = "high"
    else:
        request_payload["thinking"] = {"type": "disabled"}
        request_payload["temperature"] = args.temperature

    response = client.chat_completion(request_payload)
    usage = response.get("usage") or {}
    cost = actual_cost_usd(args.model, usage)
    choices = response.get("choices") or []
    if not choices:
        return {}, usage, cost, "DeepSeek response has no choices"
    content = str((choices[0].get("message") or {}).get("content") or "").strip()
    if not content:
        return {}, usage, cost, "DeepSeek returned empty content"
    try:
        parsed = _parse_layout_translations(
            content,
            unit_ids,
            allow_partial=True,
            ignore_unexpected=True,
        )
    except PipelineError as exc:
        return {}, usage, cost, str(exc)
    return parsed, usage, cost, None


def _translate_layout_with_recovery(
    client: DeepSeekClient,
    batch: TranslationBatch,
    target_ids: list[str],
    unit_map: dict[str, SemanticUnit],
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
            parsed, usage, cost, response_error = _request_layout_units(
                client,
                batch.index,
                remaining,
                unit_map,
                before,
                after,
                glossary,
                args,
            )
            request_count += 1
            _add_usage(total_usage, usage)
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
            remaining = [unit_id for unit_id in remaining if unit_id not in completed]
            if not remaining:
                break
            if response_attempt < args.response_retries:
                preview = ", ".join(remaining[:8])
                reason = f" ({last_error})" if last_error else ""
                print(
                    f"retry layout batch {batch.index:04d}: response omitted "
                    f"{len(remaining)} target IDs{reason}; retrying only {preview}"
                )

        if not remaining:
            continue
        if len(remaining) > 1:
            midpoint = len(remaining) // 2
            left = remaining[:midpoint]
            right = remaining[midpoint:]
            print(
                f"split layout batch {batch.index:04d}: {len(remaining)} unresolved IDs "
                f"into groups of {len(left)} and {len(right)}"
            )
            queue.insert(0, right)
            queue.insert(0, left)
            continue
        reason = f": {last_error}" if last_error else ""
        raise PipelineError(
            f"Layout translation still omitted target ID {remaining[0]} after "
            f"{args.response_retries + 1} response attempts{reason}"
        )

    return completed, total_usage, total_cost, request_count


def _write_layout_translation_cache(
    translation_dir: Path,
    unit: SemanticUnit,
    translation: str,
    context_sha256: str,
    model: str,
) -> None:
    metadata = {
        "schema_version": LAYOUT_SCHEMA_VERSION,
        "unit_id": unit.id,
        "pages": unit.pages,
        "source_sha256": unit.source_sha256,
        "context_sha256": context_sha256,
        "prompt_version": LAYOUT_PROMPT_VERSION,
        "model": model,
        "translation": translation,
        "translated_at": datetime.now(timezone.utc).isoformat(),
    }
    (translation_dir / f"{unit.id}.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def _load_layout_cache(
    path: Path,
    unit: SemanticUnit,
    context_sha256: str,
    model: str,
) -> str | None:
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    if (
        payload.get("source_sha256") != unit.source_sha256
        or payload.get("context_sha256") != context_sha256
        or payload.get("model") != model
        or payload.get("prompt_version") != LAYOUT_PROMPT_VERSION
    ):
        return None
    translation = str(payload.get("translation") or "").strip()
    return translation or None


def load_layout_translations_for_render(
    units: list[SemanticUnit], out_dir: Path, model: str
) -> dict[str, str]:
    translation_dir = out_dir / "layout" / "translations"
    translations: dict[str, str] = {}
    missing: list[str] = []
    for unit in units:
        path = translation_dir / f"{unit.id}.json"
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            missing.append(unit.id)
            continue
        if (
            payload.get("source_sha256") != unit.source_sha256
            or payload.get("model") != model
        ):
            missing.append(unit.id)
            continue
        translation = str(payload.get("translation") or "").strip()
        if not translation:
            missing.append(unit.id)
            continue
        translations[unit.id] = translation
    if missing:
        raise PipelineError(
            "Render-only mode needs valid cached body translations; missing or stale IDs: "
            + ", ".join(missing[:12])
            + (f" ({len(missing)} total)" if len(missing) > 12 else "")
        )
    return translations


def _citation_cache_path(out_dir: Path, group_id: str) -> Path:
    return out_dir / "layout" / "citations" / "translations" / f"{group_id}.json"


def _write_citation_cache(
    out_dir: Path,
    prepared: PreparedCitation,
    protected_translation: str,
    model: str,
    policy: str,
) -> None:
    path = _citation_cache_path(out_dir, prepared.group.id)
    path.parent.mkdir(parents=True, exist_ok=True)
    restored = _restore_protected_tokens(
        protected_translation, prepared.protected_tokens
    )
    payload = {
        "schema_version": LAYOUT_SCHEMA_VERSION,
        "citation_prompt_version": CITATION_PROMPT_VERSION,
        "citation_policy": policy,
        "group_id": prepared.group.id,
        "page": prepared.group.page,
        "role": prepared.group.role,
        "source_sha256": prepared.group.source_sha256,
        "protected_source_sha256": sha256_text(prepared.protected_source),
        "model": model,
        "protected_tokens": prepared.protected_tokens,
        "parse_fallbacks": prepared.parse_fallbacks,
        "protected_translation": protected_translation,
        "translation": restored,
        "translated_at": datetime.now(timezone.utc).isoformat(),
    }
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def _load_citation_cache(
    out_dir: Path,
    prepared: PreparedCitation,
    model: str,
    policy: str,
) -> str | None:
    path = _citation_cache_path(out_dir, prepared.group.id)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return None
    if (
        payload.get("citation_prompt_version") != CITATION_PROMPT_VERSION
        or payload.get("citation_policy") != policy
        or payload.get("source_sha256") != prepared.group.source_sha256
        or payload.get("protected_source_sha256")
        != sha256_text(prepared.protected_source)
        or payload.get("model") != model
        or payload.get("protected_tokens") != prepared.protected_tokens
    ):
        return None
    protected_translation = str(payload.get("protected_translation") or "").strip()
    if not protected_translation or not _protected_tokens_are_valid(
        protected_translation, prepared.protected_tokens
    ):
        return None
    return _restore_protected_tokens(
        protected_translation, prepared.protected_tokens
    )


def _request_citation_units(
    client: DeepSeekClient,
    unit_ids: list[str],
    prepared_map: dict[str, PreparedCitation],
    glossary: str,
    args: argparse.Namespace,
) -> tuple[dict[str, str], dict[str, Any], float | None, str | None]:
    messages = _citation_batch_messages(
        unit_ids, prepared_map, glossary, args.citation_policy
    )
    request_payload: dict[str, Any] = {"model": args.model, "messages": messages}
    if args.thinking:
        request_payload["thinking"] = {"type": "enabled"}
        request_payload["reasoning_effort"] = "high"
    else:
        request_payload["thinking"] = {"type": "disabled"}
        request_payload["temperature"] = args.temperature
    response = client.chat_completion(request_payload)
    usage = response.get("usage") or {}
    cost = actual_cost_usd(args.model, usage)
    choices = response.get("choices") or []
    if not choices:
        return {}, usage, cost, "DeepSeek citation response has no choices"
    content = str((choices[0].get("message") or {}).get("content") or "").strip()
    if not content:
        return {}, usage, cost, "DeepSeek returned empty citation content"
    try:
        parsed = _parse_layout_translations(
            content, unit_ids, allow_partial=True, ignore_unexpected=True
        )
    except PipelineError as exc:
        return {}, usage, cost, str(exc)
    invalid_ids = [
        group_id
        for group_id, translation in parsed.items()
        if not _protected_tokens_are_valid(
            translation, prepared_map[group_id].protected_tokens
        )
    ]
    for group_id in invalid_ids:
        parsed.pop(group_id, None)
    error = (
        "protected citation tokens were omitted, changed, or duplicated for "
        + ", ".join(invalid_ids[:8])
        if invalid_ids
        else None
    )
    return parsed, usage, cost, error


def _translate_citations_with_recovery(
    client: DeepSeekClient,
    target_ids: list[str],
    prepared_map: dict[str, PreparedCitation],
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
        group = [group_id for group_id in queue.pop(0) if group_id not in completed]
        if not group:
            continue
        remaining = group
        last_error: str | None = None
        for response_attempt in range(args.response_retries + 1):
            parsed, usage, cost, response_error = _request_citation_units(
                client, remaining, prepared_map, glossary, args
            )
            request_count += 1
            _add_usage(total_usage, usage)
            total_cost += float(cost or 0)
            last_error = response_error
            new_items = {
                group_id: translation
                for group_id, translation in parsed.items()
                if group_id not in completed
            }
            if new_items:
                completed.update(new_items)
                on_partial(new_items)
            remaining = [group_id for group_id in remaining if group_id not in completed]
            if not remaining:
                break
            if response_attempt < args.response_retries:
                reason = f" ({last_error})" if last_error else ""
                print(
                    f"retry citation response: {len(remaining)} omitted groups{reason}; "
                    f"retrying only {', '.join(remaining[:6])}"
                )
        if not remaining:
            continue
        if len(remaining) > 1:
            midpoint = len(remaining) // 2
            queue.insert(0, remaining[midpoint:])
            queue.insert(0, remaining[:midpoint])
            print(
                f"split citation request: {len(remaining)} unresolved groups into "
                f"{midpoint} and {len(remaining) - midpoint}"
            )
            continue
        reason = f": {last_error}" if last_error else ""
        raise PipelineError(
            f"Citation translation still omitted {remaining[0]} after "
            f"{args.response_retries + 1} attempts{reason}"
        )
    return completed, total_usage, total_cost, request_count


def _citation_batches(
    prepared: list[PreparedCitation], max_words: int, max_chars: int
) -> list[list[str]]:
    batches: list[list[str]] = []
    current: list[str] = []
    words = 0
    chars = 0
    for item in prepared:
        item_words = item.group.word_count
        item_chars = len(item.protected_source)
        if current and (words + item_words > max_words or chars + item_chars > max_chars):
            batches.append(current)
            current = []
            words = 0
            chars = 0
        current.append(item.group.id)
        words += item_words
        chars += item_chars
    if current:
        batches.append(current)
    return batches


def prepare_citation_groups(
    groups: list[CitationGroup],
    frame_map: dict[str, Any],
    policy: str,
) -> list[PreparedCitation]:
    return [_protect_citation_group(group, frame_map, policy) for group in groups]


def print_citation_estimate(
    prepared: list[PreparedCitation], model: str
) -> dict[str, Any]:
    source = "\n".join(item.protected_source for item in prepared)
    input_tokens = estimate_source_tokens(source)
    output_tokens = estimate_chinese_output_tokens(
        "\n".join(item.group.source_text for item in prepared)
    )
    cost = estimate_cost_usd(model, input_tokens, output_tokens)
    summary = {
        "groups": len(prepared),
        "words": sum(item.group.word_count for item in prepared),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "estimated_cost_usd": cost,
        "parse_fallbacks": sum(item.parse_fallbacks for item in prepared),
    }
    print("citation refresh estimate")
    print(f"  groups: {summary['groups']}")
    print(f"  source words: {summary['words']:,}")
    print(f"  protected input tokens: {input_tokens:,}")
    print(f"  output tokens: {output_tokens:,}")
    print(f"  conservative parse fallbacks: {summary['parse_fallbacks']}")
    if cost is None:
        print(f"  cost: unknown pricing for model {model}")
    else:
        print(f"  base cost: ${cost:.6f} with {model}")
    return summary


def translate_citation_groups(
    prepared: list[PreparedCitation],
    out_dir: Path,
    glossary: str,
    args: argparse.Namespace,
    *,
    strict_cache: bool = False,
) -> tuple[dict[str, str], dict[str, Any]]:
    if args.citation_policy == "preserve":
        return (
            {item.group.id: item.group.source_text for item in prepared},
            {
                "refreshed": 0,
                "cached": 0,
                "parse_fallbacks": sum(item.parse_fallbacks for item in prepared),
            },
        )
    prepared_map = {item.group.id: item for item in prepared}
    translations: dict[str, str] = {}
    for item in prepared:
        if args.force and args.refresh_citations:
            continue
        cached = _load_citation_cache(
            out_dir, item, args.model, args.citation_policy
        )
        if cached:
            translations[item.group.id] = cached
    pending = [item for item in prepared if item.group.id not in translations]
    if not args.refresh_citations:
        if strict_cache and pending:
            raise PipelineError(
                "Render-only mode needs valid citation caches; missing or stale groups: "
                + ", ".join(item.group.id for item in pending[:12])
                + (f" ({len(pending)} total)" if len(pending) > 12 else "")
            )
        return (
            translations,
            {
                "refreshed": 0,
                "cached": len(translations),
                "parse_fallbacks": sum(item.parse_fallbacks for item in prepared),
            },
        )
    if not pending:
        return (
            translations,
            {
                "refreshed": 0,
                "cached": len(translations),
                "parse_fallbacks": sum(item.parse_fallbacks for item in prepared),
            },
        )
    api_key = args.api_key or os.environ.get("DEEPSEEK_API_KEY")
    if not api_key and not args.mock:
        raise PipelineError("Set DEEPSEEK_API_KEY or pass --api-key for citation refresh.")
    client = (
        DeepSeekClient(api_key, args.base_url, args.timeout, args.retries)
        if api_key
        else None
    )
    total_usage: dict[str, int] = {}
    total_cost = 0.0
    request_count = 0
    refreshed = 0
    for batch_index, target_ids in enumerate(
        _citation_batches(pending, args.max_words, args.max_chars), start=1
    ):
        print(
            f"translate citation batch {batch_index:04d}: {len(target_ids)} groups, "
            f"{sum(prepared_map[item].group.word_count for item in target_ids)} words"
        )

        def save_partial(items: dict[str, str]) -> None:
            for group_id, protected_translation in items.items():
                _write_citation_cache(
                    out_dir,
                    prepared_map[group_id],
                    protected_translation,
                    args.model,
                    args.citation_policy,
                )

        if args.mock:
            protected_results = {
                group_id: prepared_map[group_id].protected_source
                for group_id in target_ids
            }
            usage = {
                "prompt_tokens": estimate_source_tokens(
                    "\n".join(protected_results.values())
                ),
                "completion_tokens": sum(
                    prepared_map[group_id].group.word_count for group_id in target_ids
                ),
            }
            cost = estimate_cost_usd(
                args.model, usage["prompt_tokens"], usage["completion_tokens"]
            )
            requests = 0
            save_partial(protected_results)
        else:
            assert client is not None
            protected_results, usage, cost, requests = _translate_citations_with_recovery(
                client,
                target_ids,
                prepared_map,
                glossary,
                args,
                save_partial,
            )
        _add_usage(total_usage, usage)
        total_cost += float(cost or 0)
        request_count += requests
        refreshed += len(protected_results)
        translations.update(
            {
                group_id: _restore_protected_tokens(
                    protected_translation,
                    prepared_map[group_id].protected_tokens,
                )
                for group_id, protected_translation in protected_results.items()
            }
        )
    stats = {
        "refreshed": refreshed,
        "cached": len(translations) - refreshed,
        "parse_fallbacks": sum(item.parse_fallbacks for item in prepared),
        "usage": total_usage,
        "cost_usd": total_cost,
        "api_request_count": request_count,
    }
    (out_dir / "citation_usage_summary.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return translations, stats


def translate_layout_batches(
    units: list[SemanticUnit],
    batches: list[TranslationBatch],
    out_dir: Path,
    glossary: str,
    args: argparse.Namespace,
) -> dict[str, str]:
    api_key = args.api_key or os.environ.get("DEEPSEEK_API_KEY")
    if not api_key and not args.mock:
        raise PipelineError("Set DEEPSEEK_API_KEY or pass --api-key.")
    client = (
        DeepSeekClient(api_key, args.base_url, args.timeout, args.retries) if api_key else None
    )
    unit_map = {unit.id: unit for unit in units}
    unit_indexes = {unit.id: index for index, unit in enumerate(units)}
    translation_dir = out_dir / "layout" / "translations"
    batch_output_dir = out_dir / "layout" / "batches" / "zh"
    translation_dir.mkdir(parents=True, exist_ok=True)
    batch_output_dir.mkdir(parents=True, exist_ok=True)
    translations: dict[str, str] = {}
    prompt_tokens = 0
    completion_tokens = 0
    total_cost = 0.0

    for batch in batches:
        start_index = unit_indexes[batch.unit_ids[0]]
        end_index = unit_indexes[batch.unit_ids[-1]] + 1
        before = select_context_before(
            units, start_index, translations, args.context_before_tokens
        )
        after = select_context_after(units, end_index, args.context_after_tokens)
        context_payload = {
            "before": before,
            "after": after,
            "glossary": glossary,
            "model": args.model,
            "prompt_version": LAYOUT_PROMPT_VERSION,
            "custom_prompt": _layout_system_prompt(args.prompt),
        }
        context_sha256 = sha256_text(json.dumps(context_payload, ensure_ascii=False, sort_keys=True))
        cached: dict[str, str] = {}
        if not args.force:
            for unit_id in batch.unit_ids:
                value = _load_layout_cache(
                    translation_dir / f"{unit_id}.json",
                    unit_map[unit_id],
                    context_sha256,
                    args.model,
                )
                if value:
                    cached[unit_id] = value
        if len(cached) == len(batch.unit_ids):
            translations.update(cached)
            batch_metadata_path = batch_output_dir / f"{batch.index:04d}.json"
            if batch_metadata_path.exists():
                try:
                    batch_metadata = json.loads(batch_metadata_path.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    batch_metadata = {}
                if (
                    batch_metadata.get("context_sha256") == context_sha256
                    and batch_metadata.get("unit_ids") == batch.unit_ids
                ):
                    cached_usage = batch_metadata.get("usage") or {}
                    prompt_tokens += int(cached_usage.get("prompt_tokens") or 0)
                    completion_tokens += int(cached_usage.get("completion_tokens") or 0)
                    total_cost += float(
                        batch_metadata.get("estimated_or_actual_cost_usd") or 0
                    )
            print(
                f"skip layout batch {batch.index:04d}/{len(batches):04d}: already translated"
            )
            continue

        translations.update(cached)
        pending_ids = [unit_id for unit_id in batch.unit_ids if unit_id not in cached]
        print(
            f"translate layout batch {batch.index:04d}/{len(batches):04d}: "
            f"{len(pending_ids)}/{len(batch.unit_ids)} pending units, {batch.word_count} words"
        )

        def cache_partial(items: dict[str, str]) -> None:
            for unit_id, translation in items.items():
                _write_layout_translation_cache(
                    translation_dir,
                    unit_map[unit_id],
                    translation,
                    context_sha256,
                    args.model,
                )

        request_count = 0
        if args.mock:
            result = {
                unit_id: f"【模拟译文】{unit_map[unit_id].source_text}"
                for unit_id in pending_ids
            }
            request_batch = TranslationBatch(
                index=batch.index,
                unit_ids=pending_ids,
                word_count=sum(unit_map[unit_id].word_count for unit_id in pending_ids),
                char_count=sum(unit_map[unit_id].char_count for unit_id in pending_ids),
            )
            messages = _layout_batch_messages(
                request_batch, unit_map, before, after, glossary, args.prompt
            )
            usage = {
                "prompt_tokens": estimate_source_tokens(messages[1]["content"]),
                "completion_tokens": estimate_chinese_output_tokens(
                    "\n".join(unit_map[unit_id].source_text for unit_id in pending_ids)
                ),
            }
            cost = estimate_cost_usd(
                args.model, usage["prompt_tokens"], usage["completion_tokens"]
            )
            cache_partial(result)
        else:
            assert client is not None
            result, usage, cost, request_count = _translate_layout_with_recovery(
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

        prompt_tokens += int(usage.get("prompt_tokens") or 0)
        completion_tokens += int(usage.get("completion_tokens") or 0)
        total_cost += float(cost or 0)
        translations.update(result)
        missing_after_recovery = [
            unit_id for unit_id in batch.unit_ids if not translations.get(unit_id)
        ]
        if missing_after_recovery:
            raise PipelineError(
                "Layout recovery ended with missing target IDs: "
                + ", ".join(missing_after_recovery[:8])
            )
        batch_metadata = {
            "batch": batch.index,
            "unit_ids": batch.unit_ids,
            "context_sha256": context_sha256,
            "context_before_ids": [item["id"] for item in before],
            "context_after_ids": [item["id"] for item in after],
            "cached_unit_count": len(cached),
            "api_request_count": request_count,
            "usage": usage,
            "estimated_or_actual_cost_usd": cost,
            "translated_at": datetime.now(timezone.utc).isoformat(),
        }
        (batch_output_dir / f"{batch.index:04d}.json").write_text(
            json.dumps(batch_metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    summary = {
        "layout_mode": "preserve",
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cost_usd": total_cost,
        "unit_count": len(units),
        "batch_count": len(batches),
    }
    (out_dir / "usage_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return translations


def print_layout_estimate(
    units: list[SemanticUnit], batches: list[TranslationBatch], model: str
) -> None:
    source_text = "\n".join(unit.source_text for unit in units)
    input_tokens = estimate_source_tokens(source_text)
    output_tokens = estimate_chinese_output_tokens(source_text)
    cost = estimate_cost_usd(model, input_tokens, output_tokens)
    print("estimate")
    print("  layout: preserve")
    print(f"  semantic units: {len(units)}")
    print(f"  cross-page units: {sum(1 for unit in units if unit.crosses_page)}")
    print(f"  sliding-window batches: {len(batches)}")
    print(f"  source words: {sum(unit.word_count for unit in units):,}")
    print(f"  base input tokens: {input_tokens:,} plus context windows")
    print(f"  output tokens: {output_tokens:,}")
    if cost is None:
        print(f"  base cost: unknown pricing for model {model}")
    else:
        print(f"  base cost: ${cost:.6f} with {model}, before repeated context")


def run_preserve_layout(args: argparse.Namespace) -> int:
    print(f"extract fixed layout: {args.pdf}")
    layout = extract_layout(args.pdf)
    units = build_semantic_units(layout)
    if not units:
        raise PipelineError("No fixed-layout semantic units were created.")
    citation_groups = build_citation_groups(layout, units)
    prepared_citations = prepare_citation_groups(
        citation_groups, layout.frame_map(), args.citation_policy
    )
    batches = build_translation_batches(units, args.max_words, args.max_chars)
    save_layout_artifacts(args.out, layout, units, batches)
    save_citation_artifacts(args.out, citation_groups)
    (args.out / "book.en.md").write_text(source_markdown(layout), encoding="utf-8")
    image_pages = [page.number for page in layout.pages if page.image_rects]
    manifest = {
        "schema_version": LAYOUT_SCHEMA_VERSION,
        "layout": "preserve",
        "input_pdf": str(args.pdf),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "page_count": layout.page_count,
        "image_pages": image_pages,
        "semantic_unit_count": len(units),
        "cross_page_unit_count": sum(1 for unit in units if unit.crosses_page),
        "batch_count": len(batches),
        "citation_group_count": len(citation_groups),
        "citation_policy": args.citation_policy,
        "context_before_tokens": args.context_before_tokens,
        "context_after_tokens": args.context_after_tokens,
    }
    (args.out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print_layout_estimate(units, batches, args.model)
    if args.refresh_citations:
        print_citation_estimate(prepared_citations, args.model)
    if args.estimate_only:
        print(f"wrote fixed-layout source artifacts under: {args.out}")
        return 0

    glossary = read_glossary(args.glossary)
    if args.render_only or args.refresh_citations:
        translations = load_layout_translations_for_render(units, args.out, args.model)
        print(f"loaded {len(translations)} cached body translations")
    else:
        translations = translate_layout_batches(units, batches, args.out, glossary, args)
    citation_translations, citation_stats = translate_citation_groups(
        prepared_citations,
        args.out,
        glossary,
        args,
        strict_cache=args.render_only,
    )
    combined_path = args.out / "book.zh.md"
    combined_path.write_text(translated_markdown(units, translations), encoding="utf-8")
    print(f"wrote Chinese Markdown: {combined_path}")
    if not args.no_pdf:
        pdf_path = args.pdf_output or (args.out / "book.zh.pdf")
        render_font, pre_subset_font = pre_subset_layout_font(
            args.layout_font,
            args.out,
            [
                *translations.values(),
                *citation_translations.values(),
                *(
                    frame.text
                    for page in layout.pages
                    for frame in page.frames
                    if frame.translatable
                ),
            ],
        )
        if pre_subset_font["enabled"]:
            print(
                "prepared layout font subset: "
                f"{pre_subset_font['render_size_bytes'] / 1_000_000:.2f} MB "
                f"(source {pre_subset_font['source_size_bytes'] / 1_000_000:.2f} MB)"
            )
        else:
            print(
                "layout font pre-subsetting unavailable; embedding the source font: "
                f"{pre_subset_font['reason']}"
            )
        report = compose_preserved_pdf(
            args.pdf,
            pdf_path,
            layout,
            units,
            translations,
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
            subset_fonts=False,
        )
        report["font"] = pre_subset_font["source_font"]
        report["render_font"] = str(render_font)
        report["pre_subset_font"] = pre_subset_font
        report["font_subsetting_skipped"] = (
            "render font was pre-subset before embedding"
            if pre_subset_font["enabled"]
            else "source PDF fonts left unchanged after render-font subsetting failed"
        )
        report_path = (
            pdf_path.with_suffix(".layout_report.json")
            if args.pdf_output
            else args.out / "layout_report.json"
        )
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(f"wrote fixed-layout Chinese PDF: {pdf_path}")
        print(
            f"layout report: {report['translated_units']}/{report['unit_count']} units rendered, "
            f"{report['issue_count']} issues, "
            f"structural checks={'passed' if report['structural']['structural_checks_passed'] else 'failed'}"
        )
        if args.strict_layout and (
            report["issue_count"] or not report["structural"]["structural_checks_passed"]
        ):
            raise PipelineError(f"Strict layout validation failed; see {report_path}")
    return 0


def print_estimate(chunks: list[Chunk], model: str) -> None:
    source_text = "\n".join(chunk.text for chunk in chunks)
    input_tokens = estimate_source_tokens(source_text)
    output_tokens = estimate_chinese_output_tokens(source_text)
    cost = estimate_cost_usd(model, input_tokens, output_tokens)
    source_words = count_english_words(source_text)

    print("estimate")
    print(f"  chunks: {len(chunks)}")
    print(f"  source words: {source_words:,}")
    print(f"  input tokens: {input_tokens:,}")
    print(f"  output tokens: {output_tokens:,}")
    if cost is None:
        print(f"  cost: unknown pricing for model {model}")
    else:
        print(f"  cost: ${cost:.6f} with {model}")


def parse_args(argv: list[str]) -> argparse.Namespace:
    load_dotenv(Path(__file__).resolve().parent / ".env")
    load_dotenv(Path(".env"))
    parser = argparse.ArgumentParser(
        description="Translate an English PDF book into Simplified Chinese with DeepSeek."
    )
    parser.add_argument("pdf", type=Path, help="Input English PDF.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("output/translated_book"),
        help="Output directory. Default: output/translated_book",
    )
    parser.add_argument(
        "--layout",
        choices=("preserve", "reflow"),
        default="preserve",
        help="PDF layout mode. 'preserve' keeps source pages and pictures; 'reflow' rebuilds A4. Default: preserve.",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("DEEPSEEK_MODEL", DEFAULT_MODEL),
        help=f"DeepSeek model. Default: {DEFAULT_MODEL}, or DEEPSEEK_MODEL from .env.",
    )
    parser.add_argument("--api-key", help="DeepSeek API key. Defaults to DEEPSEEK_API_KEY.")
    parser.add_argument(
        "--base-url",
        default=os.environ.get("DEEPSEEK_BASE_URL", DEFAULT_BASE_URL),
        help="DeepSeek OpenAI-compatible base URL.",
    )
    parser.add_argument(
        "--glossary",
        type=Path,
        help="Optional glossary/style guide Markdown file to include with every chunk.",
    )
    parser.add_argument(
        "--prompt",
        type=Path,
        help="Optional system prompt file. Replaces the built-in translation prompt.",
    )
    parser.add_argument("--max-words", type=int, default=1500, help="Max English words per chunk.")
    parser.add_argument("--max-chars", type=int, default=12000, help="Max characters per chunk.")
    parser.add_argument(
        "--context-before-tokens",
        type=int,
        default=1200,
        help="Sliding-window token budget before each fixed-layout batch. Default: 1200.",
    )
    parser.add_argument(
        "--context-after-tokens",
        type=int,
        default=800,
        help="Sliding-window token budget after each fixed-layout batch. Default: 800.",
    )
    parser.add_argument(
        "--layout-font",
        type=Path,
        help="Optional Chinese TTF/OTF font for preserve mode; defaults to PyMuPDF china-s.",
    )
    parser.add_argument(
        "--layout-min-font-size",
        type=float,
        default=6.0,
        help="Smallest font size allowed while fitting fixed-layout text. Default: 6.",
    )
    parser.add_argument(
        "--layout-min-font-ratio",
        type=float,
        default=0.65,
        help="Smallest body-text scale relative to the source font. Default: 0.65.",
    )
    parser.add_argument(
        "--layout-line-height",
        type=float,
        default=1.18,
        help="Chinese line-height multiplier in preserve mode. Default: 1.18.",
    )
    parser.add_argument(
        "--layout-secondary-min-font-size",
        type=float,
        default=5.0,
        help="Smallest font for footnotes, references, and captions. Default: 5.",
    )
    parser.add_argument(
        "--layout-secondary-min-font-ratio",
        type=float,
        default=0.55,
        help="Smallest scale for footnotes, references, and captions. Default: 0.55.",
    )
    parser.add_argument(
        "--citation-policy",
        choices=("hybrid", "preserve", "translate"),
        default="hybrid",
        help=(
            "Citation treatment: hybrid protects metadata, preserve keeps source citations, "
            "translate translates broadly. Default: hybrid."
        ),
    )
    parser.add_argument(
        "--refresh-citations",
        action="store_true",
        help="Translate only citation groups into the separate protected citation cache.",
    )
    parser.add_argument(
        "--render-only",
        action="store_true",
        help="Compose from valid body and citation caches without calling the API.",
    )
    parser.add_argument(
        "--pdf-output",
        type=Path,
        help="Optional final PDF path; defaults to OUT/book.zh.pdf.",
    )
    parser.add_argument(
        "--complex-background-policy",
        choices=("skip", "fill"),
        default="skip",
        help="How to handle text overlapping pictures or textured backgrounds. Default: skip and report.",
    )
    parser.add_argument(
        "--strict-layout",
        action="store_true",
        help="Fail if preserve mode reports overflow, skipped regions, or structural mismatches.",
    )
    parser.add_argument("--temperature", type=float, default=0.2, help="Temperature when thinking is disabled.")
    parser.add_argument("--timeout", type=int, default=120, help="API timeout in seconds.")
    parser.add_argument("--retries", type=int, default=4, help="Retry count for transient API failures.")
    parser.add_argument(
        "--response-retries",
        type=int,
        default=2,
        help=(
            "Retry count for incomplete or invalid model responses before splitting "
            "the unresolved IDs into smaller requests. Default: 2."
        ),
    )
    parser.add_argument("--force", action="store_true", help="Retranslate chunks even if cached.")
    parser.add_argument(
        "--keep-repeated-lines",
        action="store_true",
        help="Keep repeated headers/footers instead of removing them.",
    )
    parser.add_argument("--thinking", action="store_true", help="Enable DeepSeek thinking mode.")
    parser.add_argument("--estimate-only", action="store_true", help="Extract, chunk, estimate cost, then stop.")
    parser.add_argument("--no-pdf", action="store_true", help="Skip final Chinese PDF generation.")
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Do not call DeepSeek; create mock translated chunks for local testing.",
    )
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    if not args.pdf.exists():
        raise PipelineError(f"Input PDF not found: {args.pdf}")
    if args.max_words < 100:
        raise PipelineError("--max-words should be at least 100.")
    if args.max_chars < 1000:
        raise PipelineError("--max-chars should be at least 1000.")
    if args.context_before_tokens < 0 or args.context_after_tokens < 0:
        raise PipelineError("Sliding-window token budgets cannot be negative.")
    if args.response_retries < 0:
        raise PipelineError("--response-retries cannot be negative.")
    if args.layout_min_font_size <= 0:
        raise PipelineError("--layout-min-font-size must be positive.")
    if not 0.3 <= args.layout_min_font_ratio <= 1.0:
        raise PipelineError("--layout-min-font-ratio must be between 0.3 and 1.0.")
    if not 0.8 <= args.layout_line_height <= 2.0:
        raise PipelineError("--layout-line-height must be between 0.8 and 2.0.")
    if args.layout_secondary_min_font_size <= 0:
        raise PipelineError("--layout-secondary-min-font-size must be positive.")
    if not 0.3 <= args.layout_secondary_min_font_ratio <= 1.0:
        raise PipelineError("--layout-secondary-min-font-ratio must be between 0.3 and 1.0.")
    if args.render_only and args.refresh_citations:
        raise PipelineError("--render-only and --refresh-citations cannot be used together.")
    if args.render_only and args.estimate_only:
        raise PipelineError("--render-only and --estimate-only cannot be used together.")
    if args.render_only and args.no_pdf:
        raise PipelineError("--render-only requires PDF generation; remove --no-pdf.")
    if args.layout != "preserve" and (
        args.render_only or args.refresh_citations or args.pdf_output
    ):
        raise PipelineError(
            "--render-only, --refresh-citations, and --pdf-output require --layout preserve."
        )

    args.out.mkdir(parents=True, exist_ok=True)
    if args.layout == "preserve":
        return run_preserve_layout(args)

    print(f"extract: {args.pdf}")
    markdown = extract_pdf_to_markdown(args.pdf, drop_repeated_lines=not args.keep_repeated_lines)
    source_markdown_path = args.out / "book.en.md"
    source_markdown_path.write_text(markdown, encoding="utf-8")

    chunks = chunk_markdown(markdown, max_words=args.max_words, max_chars=args.max_chars)
    if not chunks:
        raise PipelineError("No translatable chunks were created.")
    prepare_output_dir(args.out, args.pdf, chunks, args)
    print_estimate(chunks, args.model)

    if args.estimate_only:
        print(f"wrote source Markdown and chunks under: {args.out}")
        return 0

    glossary = read_glossary(args.glossary)
    translate_chunks(chunks, args.out, glossary, args)
    combined_path = combine_translations(args.out, chunks)
    print(f"wrote Chinese Markdown: {combined_path}")

    if not args.no_pdf:
        pdf_path = args.out / "book.zh.pdf"
        markdown_to_pdf(combined_path, pdf_path)
        print(f"wrote Chinese PDF: {pdf_path}")

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main(sys.argv[1:]))
    except (PipelineError, LayoutError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1)
