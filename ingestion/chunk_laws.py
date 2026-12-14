"""
chunk_laws.py — Phase 1 (Ingestion), step 2: clean text -> chunks by article.

What it does:
    1. Reads the clean pages produced by extract_laws.py (data/processed/<ID>.jsonl).
    2. Stops reading where the transitional material begins (transitorios),
       because it repeats article numbers and is rarely useful for
       personas físicas.
    3. Splits the text into articles: a new article starts at every line
       like "Artículo 27.-" or "Artículo 155.".
    4. Moves reform notes ("Párrafo reformado DOF 12-11-2021") out of the
       text and into the chunk metadata.
    5. Skips derogated articles ("Artículo 82-Ter. Se deroga.").
    6. Splits articles that are too long into parts, by paragraph.
    7. Saves every chunk to data/processed/chunks_laws.jsonl.
    8. Prints quality checks so silent mistakes become visible.

Usage (from the project root, after running extract_laws.py):
    uv run python ingestion/chunk_laws.py
"""

import json
import re
from collections import Counter
from pathlib import Path


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

INPUT_DIR = Path("data/processed")
OUTPUT_PATH = Path("data/processed/chunks_laws.jsonl")

# For each law: the first line (exact, whole line) of the material we
# exclude. Everything from that line on is ignored.
#   - CFF: the transitorios section.
#   - LISR: "Disposiciones de vigencia temporal" (temporary rules from the
#     2014 decree), which comes right after the last article (215) and
#     before the transitorios.
DOCUMENTS = [
    {"id": "CFF", "end_marker": "TRANSITORIOS"},
    {"id": "LISR", "end_marker": "DISPOSICIONES DE VIGENCIA TEMPORAL DE LA LEY DEL IMPUESTO SOBRE LA"},
]

# STRICT pattern: the line where an article really starts.
# Examples it matches:
#   "Artículo 1o.- Las personas..."      -> number "1o"
#   "Artículo 4o.-A.- Los impuestos..."  -> number "4o.-A"
#   "Artículo 17-F. ..."                 -> number "17-F"
#   "Artículo 20-Bis. El Índice..."      -> number "20-Bis"
#   "Artículo 32-B Ter. Las personas..." -> number "32-B Ter"
#   "Artículo 155. Tratándose..."        -> number "155"
# It does NOT match a reference cut at the start of a line, like
# "Artículo 27 de esta Ley", because there is no "." right after the number.
ARTICLE_START = re.compile(
    r"^Artículo "
    r"(?P<number>"                      # (?P<name>...) = a group we can read later by name
    r"\d+"                              # base number: 27
    r"o?"                               # optional ordinal "o": 1o, 4o (CFF style)
    r"(?:\.?-[A-Z])?"                   # optional letter suffix: 17-F, 4o.-A
    r"(?:[- ](?:Bis|Ter|Quáter|Quintus|Quinquies|Sexies))?"  # optional Latin suffix
    r")"
    r"\.-?"                             # closing punctuation: "." or ".-"
    r"(?:\s|$)"                         # then a space, or the end of the line
)

# BROAD pattern: any line starting with "Artículo" + a digit. Used only by
# a check: lines that match BROAD but not STRICT are either references
# (fine) or real articles with a suffix we don't know yet (must fix).
ARTICLE_START_BROAD = re.compile(r"^Artículo \d")

# STRICT pattern for structural headings: the WHOLE line is only the
# keyword plus its number, e.g. "TÍTULO IV", "CAPITULO I", "Sección III",
# "TITULO PRIMERO". The heading's name comes in the following lines.
# Requiring the whole line avoids catching a sentence cut at a line start,
# like "Sección III de este Capítulo, ...".
HEADING_START = re.compile(
    r"^(?P<keyword>TÍTULO|TITULO|CAPÍTULO|CAPITULO|SECCIÓN|SECCION|Sección)"
    r" (?:"
    r"[IVXL]+"                                                          # roman: I, IV
    r"|PRIMERO|SEGUNDO|TERCERO|CUARTO|QUINTO|SEXTO|SÉPTIMO|OCTAVO|NOVENO|DÉCIMO"  # TITULO PRIMERO
    r"|ÚNICO|UNICO"                                                     # CAPITULO UNICO (with and without accent)
    r"|Primera|Segunda|Tercera|Cuarta|Quinta|Sexta|Séptima|Octava|Novena|Décima"  # Sección Primera
    r")$"
)

# BROAD pattern for headings, used only by a check (same idea as articles).
HEADING_START_BROAD = re.compile(r"^(TÍTULO|TITULO|CAPÍTULO|CAPITULO|SECCIÓN|SECCION|Sección)\b")

# Maps each keyword spelling to the metadata field it fills.
HEADING_LEVEL = {
    "TÍTULO": "title", "TITULO": "title",
    "CAPÍTULO": "chapter", "CAPITULO": "chapter",
    "SECCIÓN": "section", "SECCION": "section", "Sección": "section",
}

# A reform note always contains "DOF" followed by a date dd-mm-yyyy.
# Their wording varies a lot ("Párrafo reformado DOF ...", "Multa ...
# compilada por resolución miscelánea fiscal DOF ..."), so we detect them
# by the date, not by the first word.
REFORM_NOTE = re.compile(r"DOF \d{2}-\d{2}-\d{4}")

# A derogated article has no legal content, e.g. "Artículo 82-Ter. Se deroga."
DEROGATED_BODY = re.compile(r"^\(?Se deroga\)?\.?$")

# Maximum chunk size, in approximate tokens. PROVISIONAL: the real limit
# depends on the embedding model, which we choose in Phase 3.
MAX_TOKENS = 2000

# Rough rule: one token is about 4 characters of Spanish text.
CHARS_PER_TOKEN = 4


# ---------------------------------------------------------------------------
# Functions
# ---------------------------------------------------------------------------

def approx_tokens(text):
    """
    Estimates how many tokens a text has, without loading a tokenizer.

    Input:
        text (str): any text.
    Output:
        int: approximate token count.
    Example:
        >>> approx_tokens("Artículo 1o.- Las personas")  # 26 characters
        6
    """
    return len(text) // CHARS_PER_TOKEN


def load_lines(document_id, end_marker):
    """
    Reads the clean pages of one law and returns its lines in order,
    each tagged with its page. Stops at the end marker.

    Input:
        document_id (str): e.g. "CFF".
        end_marker (str): exact line where the excluded material starts.
    Output:
        tuple(list[tuple(int, str)], int | None):
            - lines as (page, line) pairs.
            - page where the end marker was found (None if never found).
    Example:
        >>> lines, end_page = load_lines("CFF", "TRANSITORIOS")
        >>> lines[0]
        (1, 'TEXTO VIGENTE')
    """
    lines = []
    input_path = INPUT_DIR / f"{document_id}.jsonl"

    with open(input_path, encoding="utf-8") as file:
        for raw_record in file:
            record = json.loads(raw_record)

            for line in record["text"].split("\n"):
                if line == end_marker:
                    return lines, record["page"]
                lines.append((record["page"], line))

    return lines, None  # the marker never appeared: the check will report it


def update_headings(headings, level, text):
    """
    Records a new structural heading and clears the levels below it:
    a new TÍTULO starts with no chapter or section yet, and a new
    CAPÍTULO starts with no section yet.

    Input:
        headings (dict): current headings, keys "title", "chapter", "section".
        level (str): "title", "chapter" or "section".
        text (str): full heading, e.g. "TÍTULO IV DE LAS PERSONAS FÍSICAS".
    Output:
        None (modifies headings in place).
    Example:
        >>> h = {"title": "TÍTULO II ...", "chapter": "CAPÍTULO III ...", "section": None}
        >>> update_headings(h, "title", "TÍTULO IV DE LAS PERSONAS FÍSICAS")
        >>> h
        {'title': 'TÍTULO IV DE LAS PERSONAS FÍSICAS', 'chapter': None, 'section': None}
    """
    headings[level] = text

    if level == "title":
        headings["chapter"] = None
        headings["section"] = None
    elif level == "chapter":
        headings["section"] = None


def split_into_articles(lines):
    """
    Groups lines into articles. A new article starts at every line that
    matches ARTICLE_START. Lines before the first article (cover page,
    "TEXTO VIGENTE", etc.) are discarded.

    Structural headings (TÍTULO / CAPÍTULO / Sección) are removed from the
    text; each article records the headings it falls under as metadata.
    A heading block is its keyword line plus the following lines (its
    name) until an empty line.

    Input:
        lines (list[tuple(int, str)]): output of load_lines().
    Output:
        list[dict]: one per article, with keys:
            "number" (str, e.g. "4o-A"),
            "headings" (dict with "title", "chapter", "section"; None if absent),
            "lines" (list[tuple(int, str)], the article's lines).
    Example:
        >>> split_into_articles([(1, "TÍTULO I"), (1, "DISPOSICIONES GENERALES"), (1, ""),
        ...                      (1, "Artículo 1. Las personas..."),
        ...                      (2, "contribuir para los gastos.")])
        [{'number': '1',
          'headings': {'title': 'TÍTULO I DISPOSICIONES GENERALES', 'chapter': None, 'section': None},
          'lines': [(1, 'Artículo 1. Las personas...'), (2, 'contribuir para los gastos.')]}]
    """
    articles = []
    current = None  # the article we are filling; None until the first one
    headings = {"title": None, "chapter": None, "section": None}

    # While reading a heading block, this holds its level and its lines.
    # None means we are not inside a heading block.
    heading_level = None
    heading_lines = []

    for page, line in lines:
        article_match = ARTICLE_START.match(line)

        # --- Inside a heading block: collect its name until it ends. ---
        if heading_level is not None:
            # The block ends at an empty line, or (just in case) when an
            # article starts right away without an empty line.
            if line == "" or article_match:
                update_headings(headings, heading_level, " ".join(heading_lines))
                heading_level = None
                heading_lines = []
            else:
                # Notes like "Denominación del Capítulo reformada DOF ..."
                # are not part of the heading's name.
                if not REFORM_NOTE.search(line):
                    heading_lines.append(line)
                continue  # heading lines never go into an article

        # --- A heading block starts. ---
        heading_match = HEADING_START.match(line)
        if heading_match:
            heading_level = HEADING_LEVEL[heading_match.group("keyword")]
            heading_lines = [line]
            continue

        # --- An article starts. ---
        if article_match:
            # Remove dots from the number so it is clean for citations:
            # "4o.-A" -> "4o-A".
            number = article_match.group("number").replace(".", "")
            current = {
                "number": number,
                # dict(headings) makes a COPY. Without it, every article
                # would share the same dict and end up with the last headings.
                "headings": dict(headings),
                "lines": [],
            }
            articles.append(current)

        if current is not None:
            current["lines"].append((page, line))

    return articles


def separate_reform_notes(article_lines):
    """
    Moves reform-note lines out of the article text.

    Input:
        article_lines (list[tuple(int, str)]): lines of one article.
    Output:
        tuple(list[tuple(int, str)], list[str]):
            - the article lines without notes.
            - the notes, in the order they appeared.
    Example:
        >>> separate_reform_notes([(5, "I. Los ingresos..."),
        ...                        (5, "Fracción reformada DOF 12-11-2021")])
        ([(5, 'I. Los ingresos...')], ['Fracción reformada DOF 12-11-2021'])
    """
    kept_lines = []
    notes = []

    for page, line in article_lines:
        if REFORM_NOTE.search(line):
            notes.append(line)
        else:
            kept_lines.append((page, line))

    return kept_lines, notes


def build_paragraphs(article_lines):
    """
    Joins the article's lines into paragraphs. In the PDF, an empty line
    separates paragraphs; the other line breaks only come from the page
    width, so inside a paragraph we join lines with a space.

    Input:
        article_lines (list[tuple(int, str)]): lines of one article.
    Output:
        list[dict]: one per paragraph, with keys
            "text" (str) and "pages" (set[int], pages it spans).
    Example:
        >>> build_paragraphs([(3, "Artículo 5o.- Las disposiciones"),
        ...                   (3, "fiscales son de aplicación estricta."),
        ...                   (3, ""),
        ...                   (4, "Otras disposiciones...")])
        [{'text': 'Artículo 5o.- Las disposiciones fiscales son de aplicación estricta.', 'pages': {3}},
         {'text': 'Otras disposiciones...', 'pages': {4}}]
    """
    paragraphs = []
    current_lines = []
    current_pages = set()

    for page, line in article_lines:
        if line == "":
            # Empty line: the current paragraph ends (if it has content).
            if current_lines:
                paragraphs.append({"text": " ".join(current_lines), "pages": current_pages})
                current_lines = []
                current_pages = set()
        else:
            current_lines.append(line)
            current_pages.add(page)

    # The last paragraph has no empty line after it; save it too.
    if current_lines:
        paragraphs.append({"text": " ".join(current_lines), "pages": current_pages})

    return paragraphs


def group_paragraphs_into_parts(paragraphs, max_tokens):
    """
    Groups consecutive paragraphs into parts of at most max_tokens.
    Most articles fit in one part. A single paragraph longer than
    max_tokens becomes its own (oversized) part; a check reports it.

    Input:
        paragraphs (list[dict]): output of build_paragraphs().
        max_tokens (int): size limit per part.
    Output:
        list[dict]: one per part, with keys "text" (str) and "pages" (set[int]).
    Example:
        With max_tokens=10 and three paragraphs of ~6 tokens each, the
        result has 3 parts, because two paragraphs together exceed 10.
    """
    parts = []
    current_texts = []
    current_pages = set()

    for paragraph in paragraphs:
        # Measure the text exactly as it would be saved (paragraphs joined
        # with "\n\n"). Adding up each paragraph's tokens separately would
        # ignore the separators and the rounding, and could pass the limit.
        candidate_text = "\n\n".join(current_texts + [paragraph["text"]])

        # If adding this paragraph would exceed the limit, close the
        # current part first (only if it already has something).
        if current_texts and approx_tokens(candidate_text) > max_tokens:
            parts.append({"text": "\n\n".join(current_texts), "pages": current_pages})
            current_texts = []
            current_pages = set()

        current_texts.append(paragraph["text"])
        current_pages = current_pages | paragraph["pages"]  # | = union of sets

    if current_texts:
        parts.append({"text": "\n\n".join(current_texts), "pages": current_pages})

    return parts


def is_derogated(article_text):
    """
    Decides whether an article only says it was derogated.

    Input:
        article_text (str): full text of the article, starting with
            its "Artículo N." header.
    Output:
        bool: True if the body after the header is just "Se deroga".
    Example:
        >>> is_derogated("Artículo 82-Ter. Se deroga.")
        True
        >>> is_derogated("Artículo 93. No se pagará el impuesto...")
        False
    """
    # Remove the "Artículo N." header to keep only the body.
    header_match = ARTICLE_START.match(article_text)
    body = article_text[header_match.end():].strip()
    return bool(DEROGATED_BODY.match(body))


def make_chunks(document_id, articles):
    """
    Turns a law's articles into chunks with metadata.

    Input:
        document_id (str): e.g. "LISR".
        articles (list[dict]): output of split_into_articles().
    Output:
        tuple(list[dict], list[str]):
            - chunks, in the format saved to chunks_laws.jsonl.
            - numbers of the derogated articles that were skipped.
    Example of one chunk:
        {"chunk_id": "LISR-93-0", "document": "LISR", "article": "93",
         "part": 0, "pages": [150, 151],
         "title": "TÍTULO IV DE LAS PERSONAS FÍSICAS",
         "chapter": "CAPÍTULO I DE LOS INGRESOS POR SALARIOS ...",
         "section": None,
         "reform_notes": ["Fracción reformada DOF 12-11-2021"],
         "text": "Artículo 93. No se pagará el impuesto..."}
    """
    chunks = []
    derogated = []

    for article in articles:
        lines, notes = separate_reform_notes(article["lines"])
        paragraphs = build_paragraphs(lines)
        full_text = "\n\n".join(paragraph["text"] for paragraph in paragraphs)

        if is_derogated(full_text):
            derogated.append(article["number"])
            continue

        parts = group_paragraphs_into_parts(paragraphs, MAX_TOKENS)

        for part_number, part in enumerate(parts):
            chunks.append({
                "chunk_id": f"{document_id}-{article['number']}-{part_number}",
                "document": document_id,
                "article": article["number"],
                "part": part_number,
                "pages": sorted(part["pages"]),
                "title": article["headings"]["title"],
                "chapter": article["headings"]["chapter"],
                "section": article["headings"]["section"],
                # Notes belong to the whole article, so every part keeps them.
                "reform_notes": notes,
                "text": part["text"],
            })

    return chunks, derogated


def unrecognized_article_lines(lines):
    """
    Check (a): lines that look like an article start (BROAD pattern) but
    are not accepted by the STRICT pattern. Expected: references cut at a
    line start. Danger: a real article with an unknown suffix, which would
    be silently glued to the previous article.

    Input:
        lines (list[tuple(int, str)]): output of load_lines().
    Output:
        list[tuple(int, str)]: (page, line) of each suspicious line.
    Example:
        >>> unrecognized_article_lines([(9, "Artículo 27 de esta Ley, las..."),
        ...                             (9, "Artículo 28. Para los efectos...")])
        [(9, 'Artículo 27 de esta Ley, las...')]
    """
    suspicious = []
    for page, line in lines:
        if ARTICLE_START_BROAD.match(line) and not ARTICLE_START.match(line):
            suspicious.append((page, line))
    return suspicious


def unrecognized_heading_lines(lines):
    """
    Check (e): lines that start with a heading keyword (BROAD pattern) but
    are not accepted by the STRICT pattern. Expected: sentences cut at a
    line start ("Sección III de este Capítulo..."). Danger: a real heading
    with a format we don't know, which would stay inside an article's text.

    Input:
        lines (list[tuple(int, str)]): output of load_lines().
    Output:
        list[tuple(int, str)]: (page, line) of each suspicious line.
    Example:
        >>> unrecognized_heading_lines([(9, "CAPÍTULO II"), (9, "Sección III de este Capítulo")])
        [(9, 'Sección III de este Capítulo')]
    """
    suspicious = []
    for page, line in lines:
        if HEADING_START_BROAD.match(line) and not HEADING_START.match(line):
            suspicious.append((page, line))
    return suspicious


def duplicated_numbers(articles):
    """
    Check (b): article numbers that appear more than once. Each article
    must be unique, otherwise a citation could point to two chunks.

    Input:
        articles (list[dict]): output of split_into_articles().
    Output:
        list[str]: repeated numbers (empty list if all are unique).
    Example:
        >>> duplicated_numbers([{"number": "21"}, {"number": "21"}, {"number": "22"}])
        ['21']
    """
    counts = Counter(article["number"] for article in articles)
    return [number for number, times in counts.items() if times > 1]


def save_jsonl(chunks, output_path):
    """
    Saves chunks in JSONL format: one JSON object per line.

    Input:
        chunks (list[dict]): output of make_chunks() for all laws.
        output_path (Path): e.g. Path("data/processed/chunks_laws.jsonl").
    Output:
        None (writes the file).
    """
    with open(output_path, "w", encoding="utf-8") as file:
        for chunk in chunks:
            # ensure_ascii=False keeps accents readable ("Artículo").
            file.write(json.dumps(chunk, ensure_ascii=False) + "\n")


def main():
    """
    Builds the chunks for every law in DOCUMENTS, saves them, and prints
    the quality checks.

    Input: none (uses the configuration above).
    Output: none (writes a file and prints to the console).
    """
    all_chunks = []

    for doc in DOCUMENTS:
        lines, end_page = load_lines(doc["id"], doc["end_marker"])
        articles = split_into_articles(lines)
        chunks, derogated = make_chunks(doc["id"], articles)
        all_chunks.extend(chunks)

        print(f"\n=== {doc['id']}")
        print(f"End marker found on page: {end_page}")
        print(f"Articles: {len(articles)} (first: {articles[0]['number']}, last: {articles[-1]['number']})")
        print(f"Derogated articles skipped: {len(derogated)}")
        print(f"Chunks: {len(chunks)}")

        suspicious = unrecognized_article_lines(lines)
        print(f"(a) Lines like 'Artículo <digit>' not accepted as article start: {len(suspicious)}")
        for page, line in suspicious:
            print(f"    page {page}: {line[:90]}")

        duplicates = duplicated_numbers(articles)
        print(f"(b) Duplicated article numbers: {duplicates}")

        split_articles = sorted({chunk["article"] for chunk in chunks if chunk["part"] > 0})
        print(f"(c) Articles split into parts (> {MAX_TOKENS} tokens): {len(split_articles)} {split_articles}")

        oversized = [chunk["chunk_id"] for chunk in chunks if approx_tokens(chunk["text"]) > MAX_TOKENS]
        print(f"(d) Chunks still over {MAX_TOKENS} tokens (one huge paragraph): {oversized}")

        suspicious_headings = unrecognized_heading_lines(lines)
        print(f"(e) Lines like a heading keyword not accepted as heading: {len(suspicious_headings)}")
        for page, line in suspicious_headings:
            print(f"    page {page}: {line[:90]}")

        without_title = [article["number"] for article in articles if article["headings"]["title"] is None]
        print(f"(f) Articles without a TÍTULO: {without_title}")

    save_jsonl(all_chunks, OUTPUT_PATH)
    print(f"\nTotal: {len(all_chunks)} chunks -> {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
