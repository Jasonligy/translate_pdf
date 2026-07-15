#!/usr/bin/env python3
"""Convert a light PDF to a dark, IDE-style PDF.

Pages are rendered before their colors are changed, so this works for both
text PDFs and scanned PDFs. The output keeps page sizes, basic bookmarks, and
clickable links, but the page contents become images rather than selectable
text.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

try:
    import pymupdf as fitz
except ImportError:  # PyMuPDF versions before 1.24 use the old import name.
    try:
        import fitz  # type: ignore[no-redef]
    except ImportError:
        fitz = None  # type: ignore[assignment]

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]


RGBColor = tuple[int, int, int]


class DarkPdfError(RuntimeError):
    """An error that can be shown directly to a command-line user."""


def parse_hex_color(value: str) -> RGBColor:
    """Parse a CSS-style #RRGGBB color for argparse."""
    color = value.strip().lstrip("#")
    if len(color) != 6:
        raise argparse.ArgumentTypeError("use a color in #RRGGBB format")
    try:
        return tuple(int(color[index : index + 2], 16) for index in (0, 2, 4))  # type: ignore[return-value]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("use a color in #RRGGBB format") from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert a white-background PDF to a dark, IDE-style PDF.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("input_pdf", type=Path, help="PDF to convert")
    parser.add_argument(
        "output_pdf",
        type=Path,
        nargs="?",
        help="output path (default: INPUT-dark.pdf)",
    )
    parser.add_argument(
        "--mode",
        choices=("theme", "invert"),
        default="theme",
        help="use softer IDE colors, or invert every RGB channel exactly",
    )
    parser.add_argument(
        "--background",
        type=parse_hex_color,
        default=parse_hex_color("#1e1e1e"),
        help="page background in theme mode",
    )
    parser.add_argument(
        "--foreground",
        type=parse_hex_color,
        default=parse_hex_color("#d4d4d4"),
        help="text/line color in theme mode",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=200,
        help="rendering resolution; higher values are sharper but create larger files",
    )
    parser.add_argument("--password", help="password for an encrypted input PDF")
    parser.add_argument(
        "--hide-annotations",
        action="store_true",
        help="do not render annotations into the dark pages",
    )
    parser.add_argument(
        "--no-links",
        action="store_true",
        help="do not copy clickable links to the output",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace the output file if it already exists",
    )
    return parser


def themed_pixels(
    samples: bytes,
    width: int,
    height: int,
    stride: int,
    mode: str,
    background: RGBColor,
    foreground: RGBColor,
) -> bytes:
    """Transform packed RGB pixmap samples and return packed RGB bytes."""
    if np is None:
        raise DarkPdfError("NumPy is required; run: pip install -r requirements.txt")

    rows = np.frombuffer(samples, dtype=np.uint8).reshape(height, stride)
    rgb = rows[:, : width * 3].reshape(height, width, 3)

    if mode == "invert":
        return np.subtract(255, rgb).astype(np.uint8).tobytes()

    # Collapse source colors to luminance, then map black -> foreground and
    # white -> background. This avoids the harsh photographic-negative look
    # and gives documents the neutral palette of a dark code editor.
    rgb16 = rgb.astype(np.uint16)
    luminance = (
        (
            rgb16[:, :, 0] * 54
            + rgb16[:, :, 1] * 183
            + rgb16[:, :, 2] * 19
            + 128
        )
        >> 8
    ).astype(np.uint8)

    levels = np.arange(256, dtype=np.float32)[:, None]
    dark = np.asarray(background, dtype=np.float32)
    light = np.asarray(foreground, dtype=np.float32)
    lookup = np.rint(dark + ((255 - levels) / 255) * (light - dark))
    lookup = np.clip(lookup, 0, 255).astype(np.uint8)
    return lookup[luminance].tobytes()


def _copy_document_structure(source: Any, target: Any, copy_links: bool) -> None:
    """Copy metadata, simple bookmarks, page labels, and clickable links."""
    try:
        target.set_metadata(source.metadata)
    except (RuntimeError, ValueError):
        # Malformed third-party metadata should not prevent page conversion.
        pass

    try:
        table_of_contents = source.get_toc(simple=True)
        if table_of_contents:
            target.set_toc(table_of_contents)
    except (RuntimeError, ValueError):
        pass

    if hasattr(source, "get_page_labels") and hasattr(target, "set_page_labels"):
        try:
            labels = source.get_page_labels()
            if labels:
                target.set_page_labels(labels)
        except (RuntimeError, ValueError):
            pass

    if not copy_links:
        return

    skipped = 0
    for page_number in range(source.page_count):
        source_page = source.load_page(page_number)
        target_page = target.load_page(page_number)
        source_rotation = source_page.rotation_matrix

        for link in source_page.get_links():
            try:
                copied: dict[str, Any] = {
                    "kind": link["kind"],
                    "from": fitz.Rect(link["from"]) * source_rotation,
                }
                for key in ("page", "uri", "file", "name", "zoom"):
                    if key in link:
                        copied[key] = link[key]

                destination = link.get("to")
                destination_page = int(link.get("page", -1))
                if destination is not None:
                    if 0 <= destination_page < source.page_count:
                        target_rotation = source.load_page(destination_page).rotation_matrix
                        destination = fitz.Point(destination) * target_rotation
                    copied["to"] = destination

                target_page.insert_link(copied)
            except (KeyError, TypeError, ValueError, RuntimeError):
                skipped += 1

    if skipped:
        print(f"warning: could not copy {skipped} link(s)", file=sys.stderr)


def convert_pdf(
    input_path: Path,
    output_path: Path,
    *,
    dpi: int,
    mode: str,
    background: RGBColor,
    foreground: RGBColor,
    password: str | None,
    show_annotations: bool,
    copy_links: bool,
    overwrite: bool,
) -> None:
    if fitz is None:
        raise DarkPdfError("PyMuPDF is required; run: pip install -r requirements.txt")
    if np is None:
        raise DarkPdfError("NumPy is required; run: pip install -r requirements.txt")
    if not input_path.is_file():
        raise DarkPdfError(f"input PDF not found: {input_path}")
    if not 72 <= dpi <= 600:
        raise DarkPdfError("--dpi must be between 72 and 600")

    input_path = input_path.resolve()
    output_path = output_path.expanduser().resolve()
    if input_path == output_path:
        raise DarkPdfError("input and output paths must be different")
    if output_path.exists() and not overwrite:
        raise DarkPdfError(f"output already exists (use --overwrite): {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output_path.stem}.", suffix=".pdf", dir=output_path.parent
    )
    os.close(file_descriptor)
    temporary_path = Path(temporary_name)
    temporary_path.unlink()

    try:
        with fitz.open(str(input_path)) as source, fitz.open() as target:
            if source.needs_pass and (not password or not source.authenticate(password)):
                raise DarkPdfError("the input PDF is encrypted; provide the correct --password")
            if source.page_count == 0:
                raise DarkPdfError("the input PDF has no pages")

            scale = dpi / 72
            matrix = fitz.Matrix(scale, scale)
            for page_number, source_page in enumerate(source, start=1):
                pixmap = source_page.get_pixmap(
                    matrix=matrix,
                    colorspace=fitz.csRGB,
                    alpha=False,
                    annots=show_annotations,
                )
                pixels = themed_pixels(
                    pixmap.samples,
                    pixmap.width,
                    pixmap.height,
                    pixmap.stride,
                    mode,
                    background,
                    foreground,
                )
                dark_pixmap = fitz.Pixmap(
                    fitz.csRGB, pixmap.width, pixmap.height, pixels, False
                )
                target_page = target.new_page(
                    width=source_page.rect.width, height=source_page.rect.height
                )
                target_page.insert_image(
                    target_page.rect, pixmap=dark_pixmap, keep_proportion=False
                )
                print(f"converted page {page_number}/{source.page_count}")

            _copy_document_structure(source, target, copy_links)
            target.save(str(temporary_path), garbage=4, deflate=True)

        temporary_path.replace(output_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    output_pdf = args.output_pdf
    if output_pdf is None:
        output_pdf = args.input_pdf.with_name(f"{args.input_pdf.stem}-dark.pdf")

    try:
        convert_pdf(
            args.input_pdf.expanduser(),
            output_pdf,
            dpi=args.dpi,
            mode=args.mode,
            background=args.background,
            foreground=args.foreground,
            password=args.password,
            show_annotations=not args.hide_annotations,
            copy_links=not args.no_links,
            overwrite=args.overwrite,
        )
    except (DarkPdfError, OSError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(f"dark PDF written to: {output_pdf.expanduser().resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
