"""
extract_laws.py — Phase 1 (Ingestion), step 1: PDF -> clean text.

What it does:
    1. Reads each law PDF (CFF and LISR) page by page.
    2. Removes the repeated page header by matching lines against known
       patterns (by CONTENT, never by position).
    3. Saves the clean text to data/processed/<ID>.jsonl,
       one JSON record per page.
    4. Runs two checks to catch cleaning mistakes:
       a) Pages where the number of removed lines differs from the expected one.
       b) Lines that still repeat across many pages (independent check:
          finds header lines the patterns don't know about).

Usage (from the project root):
    uv run python ingestion/extract_laws.py

Note: the RMF is NOT processed here. Its layout (Diario Oficial) is
different and will get its own cleaner.
"""

import json
import re
from collections import Counter
from pathlib import Path

import pymupdf


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DATA_DIR = Path("data")
OUTPUT_DIR = Path("data/processed")

# Each document: a short ID (used later in citations), its file, and the
# exact title that appears as the first line of the page header.
DOCUMENTS = [
    {
        "id": "CFF",
        "file": "CFF.pdf",
        "title": "CÓDIGO FISCAL DE LA FEDERACIÓN",
    },
    {
        "id": "LISR",
        "file": "Ley del ISR.pdf",
        "title": "LEY DEL IMPUESTO SOBRE LA RENTA",
    },
]

# Header lines shared by both laws (published by the Cámara de Diputados).
# Each pattern must match the WHOLE line:
#   ^ = start of line, $ = end of line.
# This way we never remove a law line that merely *contains* these words.
HEADER_PATTERNS = [
    re.compile(r"^CÁMARA DE DIPUTADOS DEL H\. CONGRESO DE LA UNIÓN$"),  # \. = literal dot
    re.compile(r"^Secretaría General$"),
    re.compile(r"^Secretaría de Servicios Parlamentarios$"),
    re.compile(r"^Última Reforma DOF \d{2}-\d{2}-\d{4}$"),  # e.g. "Última Reforma DOF 09-04-2026"
    re.compile(r"^\d+ de \d+$"),  # page number, e.g. "11 de 377"
]

# Lines we expect to remove on every page: 5 patterns + the title.
EXPECTED_REMOVED_PER_PAGE = len(HEADER_PATTERNS) + 1

# A line appearing on more than this fraction of pages is suspected to be
# a header. Law text almost never repeats an identical line across
# hundreds of pages.
REPETITION_THRESHOLD = 0.30


# ---------------------------------------------------------------------------
# Functions
# ---------------------------------------------------------------------------

def is_header_line(line):
    """
    Decides whether a line matches one of the fixed header patterns.
    The law title is NOT checked here (see clean_page).

    Input:
        line (str): one line of text, already stripped of surrounding spaces.
    Output:
        bool: True if the line belongs to the header.
    Example:
        >>> is_header_line("11 de 377")
        True
        >>> is_header_line("Artículo 27.- Las personas...")
        False
    """
    for pattern in HEADER_PATTERNS:
        if pattern.match(line):
            return True

    return False


def clean_page(raw_text, title):
    """
    Removes the header from one page and normalizes whitespace.

    Input:
        raw_text (str): page text exactly as PyMuPDF returns it.
        title (str): law title, e.g. "CÓDIGO FISCAL DE LA FEDERACIÓN".
    Output:
        tuple(str, int): (clean text, number of removed lines).
    Example:
        >>> clean_page(" \\nCÓDIGO FISCAL DE LA FEDERACIÓN \\n2 de 377 \\nArtículo 1o.- Las personas...",
        ...            "CÓDIGO FISCAL DE LA FEDERACIÓN")
        ('Artículo 1o.- Las personas...', 2)
    """
    kept_lines = []
    removed_count = 0

    # The law title also appears INSIDE the text (cover page and
    # transitional decrees). We only remove its FIRST occurrence on the
    # page, which is the header one; the others are real text.
    title_already_removed = False

    for line in raw_text.split("\n"):
        # PyMuPDF leaves trailing spaces on every line; remove them.
        line = line.strip()

        if line == title and not title_already_removed:
            title_already_removed = True
            removed_count += 1
            continue  # skip it: don't add it to the result

        if is_header_line(line):
            removed_count += 1
            continue

        kept_lines.append(line)

    # Join the lines and drop empty lines at the start and end of the page.
    # Empty lines in the middle are kept: they separate paragraphs.
    clean_text = "\n".join(kept_lines).strip()

    return clean_text, removed_count


def extract_document(pdf_path, title):
    """
    Reads a whole PDF and cleans every page.

    Input:
        pdf_path (Path): path to the PDF, e.g. Path("data/CFF.pdf").
        title (str): law title, used to recognize the header.
    Output:
        list[dict]: one entry per page, with keys:
            "page" (int, starts at 1), "text" (str), "removed_lines" (int).
    Example:
        >>> pages = extract_document(Path("data/CFF.pdf"), "CÓDIGO FISCAL DE LA FEDERACIÓN")
        >>> pages[0]["page"], pages[0]["removed_lines"]
        (1, 6)
    """
    pages = []
    document = pymupdf.open(pdf_path)

    # enumerate(..., start=1) numbers pages from 1, like the PDF does.
    for number, page in enumerate(document, start=1):
        clean_text, removed_count = clean_page(page.get_text(), title)
        pages.append({
            "page": number,
            "text": clean_text,
            "removed_lines": removed_count,
        })

    document.close()
    return pages


def pages_with_unexpected_removals(pages):
    """
    Check (a): finds pages where we did not remove exactly the expected
    number of lines. Fewer means a header line may remain; more means
    law text may have been removed.

    Input:
        pages (list[dict]): output of extract_document().
    Output:
        list[tuple(int, int)]: (page number, removed lines) for each
        anomalous page.
    Example:
        >>> pages_with_unexpected_removals([{"page": 1, "removed_lines": 7},
        ...                                 {"page": 2, "removed_lines": 6}])
        [(1, 7)]
    """
    anomalies = []
    for page in pages:
        if page["removed_lines"] != EXPECTED_REMOVED_PER_PAGE:
            anomalies.append((page["page"], page["removed_lines"]))
    return anomalies


def repeated_lines(pages, threshold):
    """
    Check (b), independent of the patterns: counts on how many pages each
    line appears and returns the ones above the threshold.

    Input:
        pages (list[dict]): output of extract_document().
        threshold (float): fraction of pages, e.g. 0.30 = 30%.
    Output:
        list[tuple(str, int)]: (line, number of pages it appears on),
        most repeated first.
    Example:
        >>> repeated_lines([{"text": "A\\nB"}, {"text": "A\\nC"}], 0.5)
        [('A', 2)]
    """
    counts = Counter()  # special dictionary: line -> number of pages

    for page in pages:
        # set() removes duplicates: if a line appears twice on the SAME
        # page, it counts once. We care about "on how many pages".
        unique_lines = set(page["text"].split("\n"))
        unique_lines.discard("")  # empty lines don't count
        counts.update(unique_lines)

    min_pages = threshold * len(pages)

    suspicious = []
    # most_common() returns (line, count) pairs sorted from highest to lowest.
    for line, times in counts.most_common():
        if times > min_pages:
            suspicious.append((line, times))
    return suspicious


def save_jsonl(pages, document_id, output_path):
    """
    Saves pages in JSONL format: one JSON object per line.
    JSONL is chosen because it can be read page by page and is easy to
    inspect in any editor.

    Input:
        pages (list[dict]): output of extract_document().
        document_id (str): e.g. "CFF".
        output_path (Path): e.g. Path("data/processed/CFF.jsonl").
    Output:
        None (writes the file).
    Example of one line of the file:
        {"document": "CFF", "page": 2, "text": "III. Contribuciones de mejoras..."}
    """
    with open(output_path, "w", encoding="utf-8") as file:
        for page in pages:
            record = {
                "document": document_id,
                "page": page["page"],
                "text": page["text"],
            }
            # ensure_ascii=False keeps accents readable ("Artículo")
            # instead of escaping them.
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def main():
    """
    Processes every document in DOCUMENTS and prints a report of the
    quality checks.

    Input: none (uses the configuration above).
    Output: none (writes files and prints to the console).
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for doc in DOCUMENTS:
        pdf_path = DATA_DIR / doc["file"]
        output_path = OUTPUT_DIR / f"{doc['id']}.jsonl"

        pages = extract_document(pdf_path, doc["title"])
        save_jsonl(pages, doc["id"], output_path)

        print(f"\n=== {doc['id']}: {len(pages)} pages -> {output_path}")

        anomalies = pages_with_unexpected_removals(pages)
        print(f"(a) Pages with removals other than {EXPECTED_REMOVED_PER_PAGE}: {len(anomalies)}")
        for number, removed in anomalies:
            print(f"    page {number}: {removed} lines removed")

        suspicious = repeated_lines(pages, REPETITION_THRESHOLD)
        print(f"(b) Lines on more than {REPETITION_THRESHOLD:.0%} of pages: {len(suspicious)}")
        for line, times in suspicious:
            print(f"    {times} pages: {line!r}")


if __name__ == "__main__":
    main()
