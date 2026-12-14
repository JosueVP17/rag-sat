"""
extract_rmf.py — Phase 1 (Ingestion), step 1 for the RMF: PDF -> clean lines with style.

Why a separate extractor: the RMF (Resolución Miscelánea Fiscal) is
published in the Diario Oficial with a different layout from the laws, and
its structure is marked by FONT STYLE, which plain text loses:
    - bold   : rule number ("2.4.12."), rule name, headings, fracción numbers
    - italic : legal basis of the rule ("CFF 27, RCFF 22")
    - normal : the rule's text

What it does:
    1. Reads the PDF line by line, keeping each line's page, block and style.
       (A "block" is a group of lines PyMuPDF considers one unit of text,
       usually a paragraph or a title.)
    2. Removes the page header ("DIARIO OFICIAL" and the publication date)
       by content.
    3. Saves one JSON record per line to data/processed/RMF_lines.jsonl.
    4. Runs the same two checks as extract_laws.py.

Usage (from the project root):
    uv run python ingestion/extract_rmf.py
"""

import json
import re
from collections import Counter
from pathlib import Path

import pymupdf


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

PDF_PATH = Path("data/Resolución Miscelánea Fiscal 2026.pdf")
OUTPUT_PATH = Path("data/processed/RMF_lines.jsonl")

# Page header lines of the Diario Oficial (whole-line match).
HEADER_PATTERNS = [
    re.compile(r"^DIARIO OFICIAL$"),
    # e.g. "Domingo 28 de diciembre de 2025"
    re.compile(r"^(Lunes|Martes|Miércoles|Jueves|Viernes|Sábado|Domingo) \d{1,2} de [a-z]+ de \d{4}$"),
]

# Lines we expect to remove on every page: one per pattern.
EXPECTED_REMOVED_PER_PAGE = len(HEADER_PATTERNS)

# Same idea as extract_laws.py: a line on more than 30% of pages is suspicious.
REPETITION_THRESHOLD = 0.30


# ---------------------------------------------------------------------------
# Functions
# ---------------------------------------------------------------------------

def is_header_line(text):
    """
    Decides whether a line is part of the Diario Oficial page header.

    Input:
        text (str): one line, already stripped.
    Output:
        bool: True if it matches a header pattern.
    Example:
        >>> is_header_line("Domingo 28 de diciembre de 2025")
        True
        >>> is_header_line("Para los efectos del artículo 27 del CFF...")
        False
    """
    for pattern in HEADER_PATTERNS:
        if pattern.match(text):
            return True
    return False


def line_style(spans):
    """
    Decides the style of a line from its spans. A "span" is a piece of the
    line with a single font; one line can mix fonts (e.g. one italic word).
    The line takes the style of MORE THAN HALF of its characters, so a
    single bold or italic word does not change the style of the whole line.

    Input:
        spans (list[dict]): PyMuPDF spans of one line, each with keys
            "text" and "font" (e.g. "Arial-BoldMT", "Arial-ItalicMT", "ArialMT").
    Output:
        str: "bold", "italic" or "normal".
    Example:
        >>> line_style([{"text": "2.4.12.", "font": "Arial-BoldMT"}])
        'bold'
        >>> line_style([{"text": "CFF 27, RCFF 22", "font": "Arial-ItalicMT"}])
        'italic'
    """
    total_chars = 0
    bold_chars = 0
    italic_chars = 0

    for span in spans:
        length = len(span["text"])
        total_chars += length
        if "Bold" in span["font"]:
            bold_chars += length
        if "Italic" in span["font"]:
            italic_chars += length

    if bold_chars > total_chars / 2:
        return "bold"
    if italic_chars > total_chars / 2:
        return "italic"
    return "normal"


def extract_lines(pdf_path):
    """
    Reads the whole PDF and returns its lines with page, block and style,
    without the page header.

    Input:
        pdf_path (Path): path to the RMF PDF.
    Output:
        tuple(list[dict], dict[int, int]):
            - lines, each {"page": int, "block": int, "style": str, "text": str}.
              "block" is a running number across the whole document, so two
              lines with the same number belong to the same block.
            - removed header lines per page: {page number: count}.
    Example:
        >>> lines, removed = extract_lines(Path("data/Resolución Miscelánea Fiscal 2026.pdf"))
        >>> lines[0]["style"], removed[1]
        ('normal', 2)
    """
    lines = []
    removed_per_page = {}
    block_counter = 0

    document = pymupdf.open(pdf_path)

    for page_number, page in enumerate(document, start=1):
        removed_per_page[page_number] = 0

        # get_text("dict") returns the page as nested data:
        # blocks -> lines -> spans (text pieces with their font).
        page_data = page.get_text("dict")

        for block in page_data["blocks"]:
            # Image blocks have no "lines" key; .get(..., []) skips them.
            for line in block.get("lines", []):
                # Ignore spans that are only spaces: they have no real style.
                spans = [span for span in line["spans"] if span["text"].strip()]
                if not spans:
                    continue

                text = "".join(span["text"] for span in line["spans"]).strip()

                if is_header_line(text):
                    removed_per_page[page_number] += 1
                    continue

                lines.append({
                    "page": page_number,
                    "block": block_counter,
                    "style": line_style(spans),
                    "text": text,
                })

            block_counter += 1

    document.close()
    return lines, removed_per_page


def pages_with_unexpected_removals(removed_per_page):
    """
    Check (a): pages where we did not remove exactly the expected number
    of header lines.

    Input:
        removed_per_page (dict[int, int]): output of extract_lines().
    Output:
        list[tuple(int, int)]: (page, removed lines) of each anomalous page.
    Example:
        >>> pages_with_unexpected_removals({1: 2, 2: 1})
        [(2, 1)]
    """
    anomalies = []
    for page, removed in removed_per_page.items():
        if removed != EXPECTED_REMOVED_PER_PAGE:
            anomalies.append((page, removed))
    return anomalies


def repeated_lines(lines, total_pages, threshold):
    """
    Check (b), independent of the patterns: lines that appear on more than
    `threshold` of the pages.

    Input:
        lines (list[dict]): output of extract_lines().
        total_pages (int): number of pages in the PDF.
        threshold (float): fraction of pages, e.g. 0.30.
    Output:
        list[tuple(str, int)]: (line text, number of pages), most repeated first.
    Example:
        >>> repeated_lines([{"page": 1, "text": "A"}, {"page": 2, "text": "A"}], 2, 0.5)
        [('A', 2)]
    """
    # For each text, the SET of pages where it appears (a set ignores
    # repeats on the same page).
    pages_by_text = {}
    for line in lines:
        pages_by_text.setdefault(line["text"], set()).add(line["page"])

    counts = Counter({text: len(pages) for text, pages in pages_by_text.items()})
    min_pages = threshold * total_pages

    suspicious = []
    for text, times in counts.most_common():
        if times > min_pages:
            suspicious.append((text, times))
    return suspicious


def save_jsonl(lines, output_path):
    """
    Saves the lines in JSONL format: one JSON object per line.

    Input:
        lines (list[dict]): output of extract_lines().
        output_path (Path): e.g. Path("data/processed/RMF_lines.jsonl").
    Output:
        None (writes the file).
    Example of one line of the file:
        {"page": 82, "block": 2051, "style": "bold", "text": "2.4.12."}
    """
    with open(output_path, "w", encoding="utf-8") as file:
        for line in lines:
            # ensure_ascii=False keeps accents readable.
            file.write(json.dumps(line, ensure_ascii=False) + "\n")


def main():
    """
    Extracts the RMF, saves its lines, and prints the quality checks.

    Input: none (uses the configuration above).
    Output: none (writes a file and prints to the console).
    """
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    lines, removed_per_page = extract_lines(PDF_PATH)
    save_jsonl(lines, OUTPUT_PATH)

    total_pages = len(removed_per_page)
    style_counts = Counter(line["style"] for line in lines)
    print(f"=== RMF: {total_pages} pages, {len(lines)} lines -> {OUTPUT_PATH}")
    print(f"Lines by style: {dict(style_counts)}")

    anomalies = pages_with_unexpected_removals(removed_per_page)
    print(f"(a) Pages with removals other than {EXPECTED_REMOVED_PER_PAGE}: {len(anomalies)}")
    for page, removed in anomalies:
        print(f"    page {page}: {removed} lines removed")

    suspicious = repeated_lines(lines, total_pages, REPETITION_THRESHOLD)
    print(f"(b) Lines on more than {REPETITION_THRESHOLD:.0%} of pages: {len(suspicious)}")
    for text, times in suspicious:
        print(f"    {times} pages: {text!r}")


if __name__ == "__main__":
    main()
