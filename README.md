# PDF Book Translator

Translate an English PDF book into Simplified Chinese with the DeepSeek API.
The default fixed-layout mode keeps the original pages, pictures, page sizes,
bookmarks, links, and page geometry while replacing source-language text.

## Make A PDF Dark

`darken_pdf.py` converts white pages with dark text into an IDE-style dark PDF.
It works with both normal and scanned PDFs.

```bash
python darken_pdf.py input.pdf
```

This creates `input-dark.pdf` with a VS Code-like `#1e1e1e` background and
`#d4d4d4` text. You can choose the output path and colors:

```bash
python darken_pdf.py input.pdf output.pdf \
  --background '#101010' \
  --foreground '#f0f0f0'
```

For a mathematically exact color negative instead of the softer grayscale
theme, use `--mode invert`. Use `--dpi 300` for sharper pages (and a larger
file), or `--overwrite` to replace an existing output.

The conversion rasterizes each page so complex PDFs and scans render
consistently. Bookmarks and clickable links are retained where possible, but
page text is no longer selectable. Run OCR on the dark output if selectable
text is required.

In the default `preserve` layout mode, the pipeline writes:

- `book.en.md` - extracted English Markdown
- `layout/pages/*.json` - page geometry, text boxes, styles, and protected image regions
- `layout/units.json` - semantic paragraphs, including paragraphs linked across pages
- `layout/batches/source/*.json` - sliding-window translation batches
- `layout/translations/*.json` - resumable translations keyed by stable unit IDs
- `layout/citations/groups.json` - page-local footnote and bibliography groups
- `layout/citations/translations/*.json` - separately refreshable citation translations
- `book.zh.md` - combined Chinese Markdown
- `book.zh.pdf` - Chinese text placed on the original PDF pages
- `layout_report.json` - overflow, complex-background, image, page, link, and bookmark checks
- `usage_summary.json` - token and cost summary

The older `reflow` mode still writes Markdown chunks and rebuilds an A4 PDF.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Then edit `.env` and set your DeepSeek key. The cheapest current model is already configured:

```dotenv
DEEPSEEK_API_KEY=your_deepseek_api_key_here
DEEPSEEK_MODEL=deepseek-v4-flash
DEEPSEEK_BASE_URL=https://api.deepseek.com
```

`.env` is ignored by git so the key stays local.

## Translate A Book

```bash
python translate_pdf.py /path/to/book.pdf --out output/book-zh
```

This uses `--layout preserve` by default. Each cross-page paragraph is joined,
translated once, and flowed through its linked text boxes on the original pages.
Pictures are never extracted or recompressed.

## Translate A Scanned Book

Use the independent scan-aware pipeline when every visible page is a scanned
image with an embedded OCR text layer:

```bash
.venv/bin/python translate_scanned_pdf.py Memoirs.pdf \
  --out output/memoirs-scanned-zh
```

Do not reuse an output directory created by `translate_pdf.py`; scan-aware
caches use a different unit layout and validation protocol.

The scanned-book pipeline:

- Detects full-page scan images without treating every OCR block as a picture caption.
- Reconstructs complete paragraphs across OCR blocks and page boundaries.
- Repairs common OCR line-wrap soft hyphens.
- Limits the number of complete paragraphs sent in one request.
- Wraps each source paragraph in immutable boundary markers.
- Rejects and retries responses that merge, split, or shift text between IDs.
- Uses `fill` rendering by default because the visible English is baked into page pixels.

Inspect extraction and estimated cost without making API calls:

```bash
.venv/bin/python translate_scanned_pdf.py Memoirs.pdf \
  --out output/memoirs-scanned-zh \
  --estimate-only
```

After a completed translation, recompose from the scan-validated cache without
API calls:

```bash
.venv/bin/python translate_scanned_pdf.py Memoirs.pdf \
  --out output/memoirs-scanned-zh \
  --render-only
```

The pipeline writes `book.ocr.raw.md` for the ungrouped OCR text,
`book.en.md` for reconstructed English paragraphs, `scan_report.json` for
scan/grouping diagnostics, and the normal translated Markdown, PDF, layout,
usage, and QA artifacts.

This command consumes an existing OCR layer; it does not OCR a pure image-only
PDF. Run OCR first if extraction reports very little translatable text.

To use the original Markdown-to-A4 behavior:

```bash
python translate_pdf.py book.pdf --out output/book-reflow-zh --layout reflow
```

For a dry-run estimate without API calls:

```bash
python translate_pdf.py /path/to/book.pdf --out output/book-zh --estimate-only
```

For a local end-to-end test without API calls:

```bash
python translate_pdf.py /path/to/book.pdf --out output/mock-book-zh --mock
```

Mock output intentionally repeats English text and may trigger overflow warnings;
it is intended to test control flow rather than typography.

## Fixed Layout And Sliding Context

Preserve mode extracts text blocks with coordinates, reconstructs semantic
paragraphs, and detects sentences continuing onto the next page. Translation
batches use a sliding context window:

- Previous source/translation pairs provide established wording.
- Only the target unit IDs are translated.
- Following source paragraphs provide look-ahead context.
- Cached translations include a context hash, glossary, prompt version, and model.

The default context budgets are 1,200 tokens before and 800 tokens after each
batch. They can be adjusted with `--context-before-tokens` and
`--context-after-tokens`.

Chinese text is fitted into linked source boxes. The compositor reduces the
font only as far as `--layout-min-font-size` (6 pt by default) and
`--layout-min-font-ratio` (65% by default). Footnotes, references, and captions
use a separate 5 pt / 55% floor and tighter line height.
Remaining overflow is reported instead of silently clipping or moving pictures.
Body and reference text is left-aligned; centered or right-aligned headings and
captions keep their source alignment. Table-of-contents and figure-list pages
are reconstructed row by row from their original line boxes, keeping nested
indentation and preventing translated entries or page numbers from merging.

Text that overlaps a picture or a textured background is skipped and reported
by default. Review `layout_report.json`, then use
`--complex-background-policy fill` only when covering that local region is
acceptable.

The compositor automatically looks for a system CJK font. Use an explicit
font when needed:

```bash
python translate_pdf.py book.pdf \
  --out output/book-zh \
  --layout-font /path/to/NotoSansCJK-Regular.ttc
```

Use `--strict-layout` to return an error when any unit overflows, is skipped,
or fails page/image/link/bookmark validation.

## Citation-Aware Translation

Preserve mode detects raised numeric citation markers, footnotes, bibliography
entries, repeated bibliography headers, and hanging indents. Superscript markers
are protected from translation and rendered at about 65% of the body size.

The default citation policy is `hybrid`: author names, journals, publication
data, years, page ranges, URLs, and citation markers are protected exactly while
titles and explanatory prose are translated. If a citation cannot be parsed
confidently, the complete source citation is retained and counted as
`citation_parse_fallback` in the layout report. Other policies are available:

```bash
python translate_pdf.py book.pdf --out output/book-zh \
  --citation-policy preserve

python translate_pdf.py book.pdf --out output/book-zh \
  --citation-policy translate
```

Citation translations use a separate cache, so existing body translations do
not need to be regenerated. Estimate citation-only API usage first:

```bash
python translate_pdf.py book.pdf --out output/book-zh \
  --refresh-citations --estimate-only
```

Then selectively refresh citations and write a candidate without replacing the
current PDF:

```bash
python translate_pdf.py book.pdf --out output/book-zh \
  --refresh-citations \
  --pdf-output output/book-zh/book.zh.citation-aware.pdf
```

Once valid body and citation caches exist, PDF composition needs no API key:

```bash
python translate_pdf.py book.pdf --out output/book-zh \
  --render-only \
  --pdf-output output/book-zh/book.zh.citation-aware.pdf
```

When `--pdf-output` is used, the report is written beside it using the suffix
`.layout_report.json`. The report includes counts by role, citation refresh and
fallback counts, recovered false-background regions, genuine image skips,
smallest rendered font, page-local reflow recoveries, preserved complex-layout
pages, and remaining overflow.

## Client Issue Sheet

After a preserve-layout run, generate a client-facing issue sheet from
`layout_report.json`:

```bash
.venv/bin/python -B generate_issue_sheet.py output/book-zh
```

This writes:

- `client_issue_sheet.md` - readable issue report
- `client_issue_sheet.html` - printable/shareable report
- `client_issue_sheet.pdf` - client-facing issue document
- `client_issue_sheet.csv` - spreadsheet tracker

The sheet includes page, section, source text, full translation, rendered text,
omitted/remaining text, frame details, severity, QA flags, and recommended
actions. It also flags likely source/target alignment risks such as mismatched
figure or chapter numbers.

## Model Choice

Default, cheapest:

```bash
python translate_pdf.py book.pdf --model deepseek-v4-flash
```

Higher quality, higher cost:

```bash
python translate_pdf.py book.pdf --model deepseek-v4-pro
```

The script disables thinking mode by default because translation normally does not need it and it can add cost. You can enable it with `--thinking`.

## Cost Estimate

DeepSeek bills by tokens, not words. The script uses DeepSeek's published rough conversion:

- `1 English character ~= 0.3 token`
- `1 Chinese character ~= 0.6 token`

With current prices in the script:

- `deepseek-v4-flash`: about `$0.50-$0.80` per 1M English words
- `deepseek-v4-pro`: about `$1.60-$2.50` per 1M English words

Actual cost is written to `usage_summary.json` when the API returns token usage.

## Glossary And Style

Create a Markdown glossary:

```markdown
John Smith: 约翰·史密斯
Acme Research Lab: Acme 研究实验室

Style:
- Use Simplified Chinese.
- Keep chapter titles concise.
- Preserve footnote markers.
```

Then pass it into every chunk:

```bash
python translate_pdf.py book.pdf --out output/book-zh --glossary glossary.md
```

## Resume And Retry

The translator is resumable. Preserve-mode cache entries include the semantic
unit source and its sliding context. Reflow-mode entries include the source
chunk. Use `--force` to translate everything again:

```bash
python translate_pdf.py book.pdf --out output/book-zh --force
```

In preserve mode, every valid unit returned by the model is cached immediately.
If a response omits one or more target IDs, the pipeline keeps the valid results
and retries only the missing IDs. If a group remains incomplete, it is split into
smaller requests automatically. After an interruption or response error, rerun
the same command without `--force`; completed units and batches are reused.

## Scanned PDFs

This script extracts embedded text. For scanned books, run OCR first:

```bash
ocrmypdf -l eng scanned.pdf scanned_ocr.pdf
python translate_pdf.py scanned_ocr.pdf --out output/book-zh
```

## Useful Options

```bash
python translate_pdf.py book.pdf \
  --out output/book-zh \
  --layout preserve \
  --model deepseek-v4-flash \
  --max-words 1500 \
  --context-before-tokens 1200 \
  --context-after-tokens 800 \
  --temperature 0.2 \
  --retries 4 \
  --response-retries 2
```

`--retries` handles transient HTTP/API failures. `--response-retries` handles
successful responses that are empty, invalid JSON, or omit requested unit IDs.

Use `--no-pdf` if you only want Markdown, or if you plan to create the final book with Pandoc, Word, InDesign, or another layout tool.
