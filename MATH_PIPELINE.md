# Math Book Translation Pipeline

`translate_math_pdf.py` is a separate fixed-layout pipeline for English-to-Chinese
mathematics books. It reuses stable extraction and composition helpers from the normal
pipeline but has its own command, prompt, formula detector, translation cache rules,
recovery logic, and QA report. It does not modify the behavior of `translate_pdf.py`.

## What It Protects

- Standalone display equations are excluded from DeepSeek and repainted from tight clips
  of the source PDF after translated prose is composed. Ordinary equation fragments remain
  vector content; oversized TeX delimiters are rasterized at high resolution to avoid
  leaking neighboring source prose into the translated page.
- Inline equations are replaced with immutable placeholders before translation and restored
  character-for-character before rendering.
- Literal LaTeX math delimiters, environments, and commands are protected, including
  `$...$`, `$$...$$`, `\(...\)`, `\[...\]`, `\begin{...}`, `\frac`, and `\alpha`.
- Equation numbers and mathematical cross-references are protected.
- Common Unicode math operators, Greek letters, superscripts, subscripts, proof-ending
  marks, and math-font spans are protected.
- Theorem-style structures are recognized: Theorem, Proposition, Definition, Lemma,
  Corollary, Axiom, Conjecture, Claim, Assumption, Example, Remark, Proof, Exercise,
  Problem, and Solution.
- Environment labels are translated while their numbering and unit boundaries are
  preserved.

If DeepSeek changes, omits, or duplicates a formula placeholder, that unit is rejected and
retried. Placeholder reordering is allowed because Chinese syntax may require it, but the
exact placeholder multiset must remain unchanged. Invalid output is never written to the
translation cache.

## API Configuration

The math pipeline uses the same local `.env` variables:

```dotenv
DEEPSEEK_API_KEY=your-key
DEEPSEEK_MODEL=deepseek-v4-flash
DEEPSEEK_BASE_URL=https://api.deepseek.com
```

## Commands

Analyze formula detection and estimate the API cost without translating:

```bash
.venv/bin/python -B translate_math_pdf.py "math-book.pdf" \
  --out output/math-book-zh \
  --estimate-only
```

Translate and render:

```bash
.venv/bin/python -B translate_math_pdf.py "math-book.pdf" \
  --out output/math-book-zh
```

Require formula and layout QA to pass:

```bash
.venv/bin/python -B translate_math_pdf.py "math-book.pdf" \
  --out output/math-book-zh \
  --strict-math \
  --strict-layout
```

Render again from validated caches without another API call:

```bash
.venv/bin/python -B translate_math_pdf.py "math-book.pdf" \
  --out output/math-book-zh \
  --render-only
```

Create both an archival PDF and a compact client-delivery PDF:

```bash
.venv/bin/python -B translate_math_pdf.py "math-book.pdf" \
  --out output/math-book-zh \
  --compact-pdf
```

The compact pass subsets embedded fonts without rasterizing pages, downsampling images, or
changing formula vectors. It is intentionally optional because whole-book font subsetting
uses substantially more memory than the bounded-memory render.

## Detection Sensitivity

The default is `balanced`.

```bash
--formula-sensitivity conservative
--formula-sensitivity balanced
--formula-sensitivity aggressive
```

- `conservative` requires stronger math evidence and reduces false formula detection.
- `balanced` is suitable for most typeset textbooks.
- `aggressive` protects more compact symbolic blocks but may leave short English fragments
  untranslated.

Always inspect `math_protection.json` after `--estimate-only` when translating a new
publisher or typesetting style.

## Output

- `book.zh.pdf`: fixed-layout Chinese PDF.
- `book.zh.compact.pdf`: optional lossless font-subsetted delivery copy.
- `book.zh.md`: Chinese text with preserved display equations included.
- `math_protection.json`: every detected display formula, inline placeholder, theorem
  environment, page, unit, and original formula.
- `math_report.json`: post-render formula checks and missing-glyph warnings.
- `layout_report.json`: normal layout and structural checks plus a `math` QA section.
- `layout/translations/*.json`: protected API response and restored client-facing text.
- `usage_summary.json`: token use, cost, request count, and protected formula count.

## Font Handling

On macOS, the command selects Arial Unicode automatically for translated prose and restored
inline formulas. Supply a broader Unicode font when a book uses specialized symbols:

```bash
--layout-font "/path/to/a-cjk-and-math-capable-font.ttf"
```

Standalone equations keep their original embedded font because the pipeline leaves those
PDF objects untouched.

## Important Limits

- A PDF does not normally contain the original LaTeX source or environment metadata. The
  pipeline infers structure from visible text, font names, alignment, operators, and
  numbering.
- Standalone equations retain their original source-PDF appearance. Inline formulas retain
  exact characters but are redrawn with the selected Unicode layout font after surrounding
  prose is translated.
- A formula converted to outlines or included inside a page image is naturally preserved,
  but its semantic content cannot be checked character-for-character.
- Unusual publisher fonts with broken character maps can extract symbols incorrectly before
  translation. Review the source previews in `math_protection.json`.
