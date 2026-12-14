"""
chunk_rmf.py — Phase 1 (Ingestion), step 2 for the RMF: styled lines -> chunks by rule.

Structure of a rule in the RMF (style in brackets):

    CFF 27, RCFF 22                                   [italic]  legal basis of the PREVIOUS rule
    Capítulo 2.5. De los avisos en el RFC             [bold]    heading (optional)
    Inscripción en el RFC de personas físicas...      [bold]    rule NAME (comes BEFORE the number)
    2.4.12.                                           [bold]    rule NUMBER, alone on its line
    Para los efectos del artículo 27 del CFF...       [normal]  rule text
    I.                                                [bold]    fracción number (part of the text)
    CFF 27, LISR 113-E                                [italic]  legal basis of THIS rule

What it does:
    1. Reads data/processed/RMF_lines.jsonl (output of extract_rmf.py).
    2. Keeps only the body: from "Título 1." (bold) to "Transitorios".
    3. Finds every rule number (bold line like "2.4.12." alone).
    4. Finds each rule's name: the bold lines right before the number,
       inside the same PyMuPDF block.
    5. Splits the rest into: rule text, legal basis (italic) and the
       headings that come after the rule (they apply to the NEXT rules).
    6. Builds chunks (name + text), splitting long rules by paragraph with
       the same function used for the laws.
    7. Saves to data/processed/chunks_rmf.jsonl and prints quality checks.

Usage (from the project root, after running extract_rmf.py):
    uv run python ingestion/chunk_rmf.py
"""

import json
import re
from collections import Counter
from pathlib import Path

# Reuse the laws' chunking pieces so both corpora are split the same way.
# This works because Python adds the script's folder (ingestion/) to the
# import path when we run "python ingestion/chunk_rmf.py".
from chunk_laws import DEROGATED_BODY, MAX_TOKENS, approx_tokens, group_paragraphs_into_parts


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

INPUT_PATH = Path("data/processed/RMF_lines.jsonl")
OUTPUT_PATH = Path("data/processed/chunks_rmf.jsonl")

# The body starts at the first BOLD line "Título 1. ..." (the index at the
# start of the PDF also lists "Título 1." but in normal font).
BODY_START = re.compile(r"^Título 1\.")

# The body ends at this exact line (transitional articles of the RMF).
BODY_END = "Transitorios"

# Rule number, alone on its line: 2 to 5 levels, ending with a dot.
#   "1.5."  "2.1.1."  "2.6.1.4."  "2.7.7.2.1."
# (?:\.\d+){1,4} = "a dot and digits", repeated 1 to 4 times.
RULE_NUMBER = re.compile(r"^\d+(?:\.\d+){1,4}\.$")

# Structural heading: keyword + number + dot, e.g.
#   "Título 2. Código Fiscal de la Federación"
#   "Capítulo 2.1. Disposiciones generales"
#   "Subsección 2.7.7.1. Disposiciones generales"
HEADING_START = re.compile(r"^(?P<keyword>Título|Capítulo|Sección|Subsección) \d+(?:\.\d+)*\.(?:\s|$)")

# Maps each keyword to the metadata field it fills, from top to bottom.
HEADING_LEVEL = {
    "Título": "title",
    "Capítulo": "chapter",
    "Sección": "section",
    "Subsección": "subsection",
}
HEADING_ORDER = ["title", "chapter", "section", "subsection"]

# A rule name longer than this many characters is suspicious: a heading may
# have been glued to it (a check reports it). We measure characters, not
# lines, because some justified names come out of the PDF one word per line.
MAX_NAME_CHARS = 300


# ---------------------------------------------------------------------------
# Functions
# ---------------------------------------------------------------------------

def load_lines(input_path):
    """
    Reads the styled lines saved by extract_rmf.py.

    Input:
        input_path (Path): e.g. Path("data/processed/RMF_lines.jsonl").
    Output:
        list[dict]: lines, each {"page", "block", "style", "text"}.
    Example:
        >>> lines = load_lines(Path("data/processed/RMF_lines.jsonl"))
        >>> sorted(lines[0].keys())
        ['block', 'page', 'style', 'text']
    """
    lines = []
    with open(input_path, encoding="utf-8") as file:
        for raw_record in file:
            lines.append(json.loads(raw_record))
    return lines


def cut_body(lines):
    """
    Keeps only the body of the RMF: from the bold "Título 1." line up to
    (not including) the "Transitorios" line.

    Input:
        lines (list[dict]): output of load_lines().
    Output:
        tuple(list[dict], int | None, int | None):
            - the body lines.
            - page where the body starts and page where it ends
              (None if the marker was not found; a check reports it).
    Example:
        >>> body, start_page, end_page = cut_body(lines)
        >>> body[0]["text"]
        'Título 1. Disposiciones generales'
    """
    start = None
    for index, line in enumerate(lines):
        if line["style"] == "bold" and BODY_START.match(line["text"]):
            start = index
            break

    if start is None:
        return [], None, None

    end = len(lines)
    for index in range(start, len(lines)):
        if lines[index]["text"] == BODY_END:
            end = index
            break

    end_page = lines[end]["page"] if end < len(lines) else None
    return lines[start:end], lines[start]["page"], end_page


def is_rule_number(line):
    """
    Decides whether a line is a rule number. It needs BOTH signals:
    alone on its line (the regex) AND bold. A reference to another rule
    cut at a line start ("2.1.29.") is in normal or italic font.

    Input:
        line (dict): one styled line.
    Output:
        bool.
    Example:
        >>> is_rule_number({"style": "bold", "text": "2.4.12."})
        True
        >>> is_rule_number({"style": "normal", "text": "2.4.12."})
        False
    """
    return line["style"] == "bold" and bool(RULE_NUMBER.match(line["text"]))


def find_name_start(lines, number_index):
    """
    Finds where a rule's name starts: walking backwards from the rule
    number, it takes the bold lines that belong to the SAME block as the
    line right before the number. Headings are bold too, but PyMuPDF puts
    them in other blocks (they are centered), so the walk stops there.

    Input:
        lines (list[dict]): body lines.
        number_index (int): index of the rule number line.
    Output:
        int: index of the first line of the name. If it equals
        number_index, the rule has no name (a check reports it).
    Example:
        Lines: [italic "CFF 10", bold "Domicilio fiscal de...", bold "2.1.5."]
        >>> find_name_start(lines, 2)
        1
    """
    if number_index == 0:
        return number_index

    name_block = lines[number_index - 1]["block"]
    start = number_index

    # Move start one line up while the line above is part of the name.
    while start - 1 >= 0:
        above = lines[start - 1]
        if above["style"] != "bold":
            break
        if above["block"] != name_block:
            break
        if HEADING_START.match(above["text"]):
            break
        start -= 1

    return start


def split_trailing_headings(rule_lines):
    """
    Separates a rule's own lines from the headings that come after it.
    Headings always come between rules, so once the first bold heading
    line appears, everything after it is heading material.

    Input:
        rule_lines (list[dict]): lines after the rule number, up to the
            next rule's name.
    Output:
        tuple(list[dict], list[dict]): (the rule's lines, heading lines).
    Example:
        Lines: [normal "Para los efectos...", italic "CFF 10",
                bold "Capítulo 2.2. De los medios electrónicos"]
        -> ([normal..., italic...], [bold "Capítulo 2.2. ..."])
    """
    for index, line in enumerate(rule_lines):
        if line["style"] == "bold" and HEADING_START.match(line["text"]):
            return rule_lines[:index], rule_lines[index:]
    return rule_lines, []


def apply_headings(headings, heading_lines):
    """
    Reads a group of heading lines and updates the current headings.
    Each line that starts with a keyword opens a new heading; the next
    bold lines continue its name (long names wrap over several lines).
    A new heading clears the levels below it.

    Input:
        headings (dict): current headings, keys from HEADING_ORDER.
        heading_lines (list[dict]): output of split_trailing_headings().
    Output:
        list[str]: texts of non-bold lines found among the headings
        (unexpected; a check reports them). Modifies headings in place.
    Example:
        >>> h = {"title": "Título 2. ...", "chapter": "Capítulo 2.1. ...", "section": None, "subsection": None}
        >>> apply_headings(h, [{"style": "bold", "text": "Capítulo 2.2. De los medios"},
        ...                    {"style": "bold", "text": "electrónicos"}])
        []
        >>> h["chapter"]
        'Capítulo 2.2. De los medios electrónicos'
    """
    unexpected = []
    current_level = None  # level of the heading whose name we are reading

    for line in heading_lines:
        if line["style"] != "bold":
            unexpected.append(line["text"])
            continue

        match = HEADING_START.match(line["text"])
        if match:
            current_level = HEADING_LEVEL[match.group("keyword")]
            headings[current_level] = line["text"]

            # Clear every level BELOW this one.
            position = HEADING_ORDER.index(current_level)
            for lower_level in HEADING_ORDER[position + 1:]:
                headings[lower_level] = None
        elif current_level is not None:
            # Continuation of the heading's name on the next line.
            headings[current_level] += " " + line["text"]

    return unexpected


def build_paragraphs(lines):
    """
    Joins lines into paragraphs using PyMuPDF blocks: consecutive lines
    with the same block number form one paragraph.

    Input:
        lines (list[dict]): styled lines.
    Output:
        list[dict]: one per paragraph, keys "text" (str) and "pages" (set[int]).
    Example:
        >>> build_paragraphs([{"block": 7, "page": 3, "text": "Para los efectos"},
        ...                   {"block": 7, "page": 3, "text": "del artículo 10."},
        ...                   {"block": 8, "page": 3, "text": "I."}])
        [{'text': 'Para los efectos del artículo 10.', 'pages': {3}}, {'text': 'I.', 'pages': {3}}]
    """
    paragraphs = []
    current_block = None

    for line in lines:
        if line["block"] != current_block:
            # A new block starts a new paragraph.
            paragraphs.append({"text": line["text"], "pages": {line["page"]}})
            current_block = line["block"]
        else:
            # Same block: continue the last paragraph.
            paragraphs[-1]["text"] += " " + line["text"]
            paragraphs[-1]["pages"].add(line["page"])

    return paragraphs


def split_into_rules(body):
    """
    Splits the body into rules, with their name, text lines, legal basis
    and headings.

    Input:
        body (list[dict]): output of cut_body().
    Output:
        tuple(list[dict], list[str]):
            - rules, each with keys: "number" (str, e.g. "2.4.12"),
              "name_lines", "text_lines", "basis_lines" (list[dict]) and
              "headings" (dict, a copy of the headings in force).
            - unexpected non-bold lines found among headings.
    """
    number_indexes = [index for index, line in enumerate(body) if is_rule_number(line)]
    name_starts = [find_name_start(body, index) for index in number_indexes]

    headings = {level: None for level in HEADING_ORDER}
    unexpected = []

    # Headings that come before the first rule (e.g. "Título 1. ...").
    if name_starts:
        _, leading_headings = split_trailing_headings(body[:name_starts[0]])
        unexpected += apply_headings(headings, leading_headings)

    rules = []
    for position, number_index in enumerate(number_indexes):
        # The rule's lines go from after its number up to where the NEXT
        # rule's name starts (or the end of the body for the last rule).
        if position + 1 < len(number_indexes):
            region_end = name_starts[position + 1]
        else:
            region_end = len(body)

        own_lines, heading_lines = split_trailing_headings(body[number_index + 1:region_end])

        rules.append({
            # "2.4.12." -> "2.4.12" (rstrip removes the final dot).
            "number": body[number_index]["text"].rstrip("."),
            "name_lines": body[name_starts[position]:number_index],
            "text_lines": [line for line in own_lines if line["style"] != "italic"],
            "basis_lines": [line for line in own_lines if line["style"] == "italic"],
            # dict(...) makes a COPY (see the same note in chunk_laws.py).
            "headings": dict(headings),
        })

        # Headings found AFTER this rule apply to the following rules.
        unexpected += apply_headings(headings, heading_lines)

    return rules, unexpected


def make_chunks(rules):
    """
    Turns rules into chunks. The rule name goes as the first paragraph of
    the text (it is part of the rule, and helps the embedding) and also
    as metadata.

    Input:
        rules (list[dict]): output of split_into_rules().
    Output:
        tuple(list[dict], list[str]):
            - chunks, in the format saved to chunks_rmf.jsonl.
            - numbers of derogated rules that were skipped.
    Example of one chunk:
        {"chunk_id": "RMF-2.1.4-0", "document": "RMF", "rule": "2.1.4",
         "rule_name": "Opción para que las personas físicas consideren como domicilio fiscal su casa habitación",
         "part": 0, "pages": [17],
         "title": "Título 2. Código Fiscal de la Federación",
         "chapter": "Capítulo 2.1. Disposiciones generales",
         "section": None, "subsection": None,
         "legal_basis": "CFF 10",
         "text": "Opción para que las personas físicas...\n\nPara los efectos del artículo 10 del CFF..."}
    """
    chunks = []
    derogated = []

    for rule in rules:
        name = " ".join(line["text"] for line in rule["name_lines"])
        legal_basis = " ".join(line["text"] for line in rule["basis_lines"])
        body_paragraphs = build_paragraphs(rule["text_lines"])

        body_text = " ".join(paragraph["text"] for paragraph in body_paragraphs).strip()
        if DEROGATED_BODY.match(body_text):
            derogated.append(rule["number"])
            continue

        # The name is the first paragraph of the chunk's text.
        name_pages = {line["page"] for line in rule["name_lines"]}
        paragraphs = [{"text": name, "pages": name_pages}] + body_paragraphs

        parts = group_paragraphs_into_parts(paragraphs, MAX_TOKENS)

        for part_number, part in enumerate(parts):
            chunks.append({
                "chunk_id": f"RMF-{rule['number']}-{part_number}",
                "document": "RMF",
                "rule": rule["number"],
                "rule_name": name,
                "part": part_number,
                "pages": sorted(part["pages"]),
                "title": rule["headings"]["title"],
                "chapter": rule["headings"]["chapter"],
                "section": rule["headings"]["section"],
                "subsection": rule["headings"]["subsection"],
                "legal_basis": legal_basis,
                "text": part["text"],
            })

    return chunks, derogated


def lonely_numbers_not_bold(body):
    """
    Check (a): lines that look like a rule number but are not bold.
    Expected: references to other rules cut at a line start. Danger: a real
    rule whose number lost its bold style, which would be glued to the
    previous rule.

    Input:
        body (list[dict]): body lines.
    Output:
        list[tuple(int, str, str)]: (page, style, text) of each such line.
    Example:
        >>> lonely_numbers_not_bold([{"page": 52, "style": "italic", "text": "2.1.29."}])
        [(52, 'italic', '2.1.29.')]
    """
    found = []
    for line in body:
        if RULE_NUMBER.match(line["text"]) and line["style"] != "bold":
            found.append((line["page"], line["style"], line["text"]))
    return found


def save_jsonl(chunks, output_path):
    """
    Saves chunks in JSONL format: one JSON object per line.

    Input:
        chunks (list[dict]): output of make_chunks().
        output_path (Path): e.g. Path("data/processed/chunks_rmf.jsonl").
    Output:
        None (writes the file).
    """
    with open(output_path, "w", encoding="utf-8") as file:
        for chunk in chunks:
            file.write(json.dumps(chunk, ensure_ascii=False) + "\n")


def main():
    """
    Builds the RMF chunks, saves them, and prints the quality checks.

    Input: none (uses the configuration above).
    Output: none (writes a file and prints to the console).
    """
    lines = load_lines(INPUT_PATH)
    body, start_page, end_page = cut_body(lines)
    rules, unexpected_in_headings = split_into_rules(body)
    chunks, derogated = make_chunks(rules)
    save_jsonl(chunks, OUTPUT_PATH)

    print(f"=== RMF: body from page {start_page} to page {end_page}")
    print(f"Rules: {len(rules)} (first: {rules[0]['number']}, last: {rules[-1]['number']})")
    print(f"Derogated rules skipped: {len(derogated)} {derogated}")
    print(f"Chunks: {len(chunks)} -> {OUTPUT_PATH}")

    lonely = lonely_numbers_not_bold(body)
    print(f"(a) Lines like a rule number but NOT bold (expected: references): {len(lonely)}")
    for page, style, text in lonely[:5]:
        print(f"    page {page} [{style}]: {text}")

    counts = Counter(rule["number"] for rule in rules)
    duplicates = [number for number, times in counts.items() if times > 1]
    print(f"(b) Duplicated rule numbers: {duplicates}")

    without_name = [rule["number"] for rule in rules if not rule["name_lines"]]
    print(f"(c) Rules without a name: {without_name}")

    long_names = []
    for rule in rules:
        name = " ".join(line["text"] for line in rule["name_lines"])
        if len(name) > MAX_NAME_CHARS:
            long_names.append((rule["number"], len(name)))
    print(f"(d) Rules with a name over {MAX_NAME_CHARS} characters (heading glued?): {long_names}")

    without_basis = [rule["number"] for rule in rules if not rule["basis_lines"]]
    print(f"(e) Rules without legal basis: {len(without_basis)} {without_basis[:15]}")

    print(f"(f) Non-bold lines found among headings: {len(unexpected_in_headings)}")
    for text in unexpected_in_headings[:5]:
        print(f"    {text[:90]}")

    split_rules = sorted({chunk["rule"] for chunk in chunks if chunk["part"] > 0})
    oversized = [chunk["chunk_id"] for chunk in chunks if approx_tokens(chunk["text"]) > MAX_TOKENS]
    print(f"(g) Rules split into parts: {len(split_rules)}; chunks still over {MAX_TOKENS} tokens: {oversized}")

    without_chapter = [rule["number"] for rule in rules if rule["headings"]["chapter"] is None]
    print(f"(h) Rules without a Capítulo: {len(without_chapter)} {without_chapter[:15]}")


if __name__ == "__main__":
    main()
