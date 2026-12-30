"""
generate_questions.py — Phase 2 (Eval set): generate the ~80 LLM questions.

Stratified sampling: the corpus is split into TOPICS and each topic has a
fixed QUOTA of questions. The quotas follow what an ordinary person asks
(relevance), not how many chunks each topic has. Totals:
    50 LISR Título IV + 20 RMF (personas físicas) + 10 CFF = 80

For each topic:
    1. Collect the chunks that belong to it (see TOPICS filters).
    2. Pick QUOTA different chunks at random (fixed SEED -> always the same).
    3. Ask the LLM for one question + answer per chunk.

Output: eval/questions/sources/generated.jsonl, one question per line. This file is
the RAW material: the user reviews every question before it enters the
final eval set.

Usage (from the project root, after running the ingestion scripts):
    uv run python eval/generate_questions.py
"""

import json
import random
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from question_generator import generate_question, source_label, word_overlap


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

LAWS_CHUNKS_PATH = Path("data/processed/chunks_laws.jsonl")
RMF_CHUNKS_PATH = Path("data/processed/chunks_rmf.jsonl")
OUTPUT_PATH = Path("eval/questions/sources/generated.jsonl")

MODEL = "gpt-6-luna"
# USD per 1M tokens (input, output). Unverified estimate (no official rate
# card for gpt-6-luna on 2026-12-15). Only used to print the cost.
PRICE_INPUT = 0.10
PRICE_OUTPUT = 0.50

SEED = 42  # fixed seed: the same chunks are picked every run

# Each topic says which chunks belong to it and how many questions it gets.
#
# "filters" is a list; a chunk belongs to the topic if it matches ANY filter.
# A filter is a dict {field: expected value}; the chunk matches if, for
# EVERY field:
#   - expected value is a string -> the chunk's field STARTS WITH it.
#   - expected value is None     -> the chunk's field is empty (None).
#
# Note: prefixes include the chapter name, not only the number, because
# "CAPÍTULO I" would also match "CAPÍTULO II", "CAPÍTULO IV", etc.
LISR_IV = "TÍTULO IV"

TOPICS = [
    # --- LISR Título IV (50) ------------------------------------------------
    {"name": "salarios", "quota": 7, "filters": [
        {"document": "LISR", "title": LISR_IV, "chapter": "CAPÍTULO I DE LOS INGRESOS POR SALARIOS"},
    ]},
    {"name": "actividades empresariales y profesionales", "quota": 7, "filters": [
        {"document": "LISR", "title": LISR_IV, "section": "SECCIÓN I DE LAS PERSONAS FÍSICAS CON ACTIVIDADES"},
    ]},
    {"name": "RESICO", "quota": 6, "filters": [
        {"document": "LISR", "title": LISR_IV, "section": "SECCIÓN IV DEL RÉGIMEN SIMPLIFICADO DE CONFIANZA"},
    ]},
    {"name": "plataformas digitales", "quota": 4, "filters": [
        {"document": "LISR", "title": LISR_IV, "section": "Sección III De los ingresos por la enajenación de bienes o la prestación de servicios a través de Internet"},
    ]},
    {"name": "arrendamiento", "quota": 5, "filters": [
        {"document": "LISR", "title": LISR_IV, "chapter": "CAPÍTULO III DE LOS INGRESOS POR ARRENDAMIENTO"},
    ]},
    {"name": "venta de bienes", "quota": 6, "filters": [
        {"document": "LISR", "title": LISR_IV, "chapter": "CAPÍTULO IV DE LOS INGRESOS POR ENAJENACIÓN DE BIENES"},
    ]},
    # General rules of Título IV (chunks with no chapter) + deductions +
    # annual return: together they answer "what do I deduct / declare".
    {"name": "disposiciones generales, deducciones y declaración anual", "quota": 9, "filters": [
        {"document": "LISR", "title": LISR_IV, "chapter": None},
        {"document": "LISR", "title": LISR_IV, "chapter": "CAPÍTULO X DE LOS REQUISITOS DE LAS DEDUCCIONES"},
        {"document": "LISR", "title": LISR_IV, "chapter": "CAPÍTULO XI DE LA DECLARACIÓN ANUAL"},
    ]},
    {"name": "intereses, premios y dividendos", "quota": 4, "filters": [
        {"document": "LISR", "title": LISR_IV, "chapter": "CAPÍTULO VI DE LOS INGRESOS POR INTERESES"},
        {"document": "LISR", "title": LISR_IV, "chapter": "CAPÍTULO VII DE LOS INGRESOS POR LA OBTENCIÓN DE PREMIOS"},
        {"document": "LISR", "title": LISR_IV, "chapter": "CAPÍTULO VIII DE LOS INGRESOS POR DIVIDENDOS"},
    ]},
    {"name": "demás ingresos", "quota": 2, "filters": [
        {"document": "LISR", "title": LISR_IV, "chapter": "CAPÍTULO IX DE LOS DEMÁS INGRESOS"},
    ]},

    # --- RMF, personas físicas chapters (20) --------------------------------
    {"name": "RMF disposiciones generales personas físicas", "quota": 3, "filters": [
        {"document": "RMF", "chapter": "Capítulo 3.11."},
    ]},
    {"name": "RMF salarios", "quota": 2, "filters": [
        {"document": "RMF", "chapter": "Capítulo 3.12."},
    ]},
    {"name": "RMF RESICO", "quota": 5, "filters": [
        {"document": "RMF", "chapter": "Capítulo 3.13."},
    ]},
    {"name": "RMF arrendamiento", "quota": 2, "filters": [
        {"document": "RMF", "chapter": "Capítulo 3.14."},
    ]},
    {"name": "RMF venta de bienes", "quota": 2, "filters": [
        {"document": "RMF", "chapter": "Capítulo 3.15."},
    ]},
    {"name": "RMF intereses", "quota": 1, "filters": [
        {"document": "RMF", "chapter": "Capítulo 3.16."},
    ]},
    {"name": "RMF declaración anual", "quota": 4, "filters": [
        {"document": "RMF", "chapter": "Capítulo 3.17."},
    ]},
    {"name": "RMF demás ingresos", "quota": 1, "filters": [
        {"document": "RMF", "chapter": "Capítulo 3.22."},
    ]},

    # --- CFF (10) -----------------------------------------------------------
    {"name": "CFF derechos y obligaciones", "quota": 6, "filters": [
        {"document": "CFF", "title": "TITULO SEGUNDO De los Derechos y Obligaciones"},
    ]},
    {"name": "CFF medios electrónicos", "quota": 2, "filters": [
        {"document": "CFF", "title": "TITULO PRIMERO", "chapter": "CAPÍTULO II DE LOS MEDIOS ELECTRÓNICOS"},
    ]},
    {"name": "CFF infracciones (multas)", "quota": 2, "filters": [
        {"document": "CFF", "title": "TITULO CUARTO", "chapter": "CAPITULO I De las infracciones"},
    ]},
]


# ---------------------------------------------------------------------------
# Functions
# ---------------------------------------------------------------------------

def load_chunks(path):
    """
    Reads chunks from a JSONL file.

    Input:
        path (Path): e.g. Path("data/processed/chunks_laws.jsonl").
    Output:
        list[dict]: the chunks.
    Example:
        >>> len(load_chunks(Path("data/processed/chunks_laws.jsonl")))
        617
    """
    chunks = []
    with open(path, encoding="utf-8") as file:
        for raw_record in file:
            chunks.append(json.loads(raw_record))
    return chunks


def matches_filter(chunk, chunk_filter):
    """
    Checks if a chunk matches ONE filter (every field must match).

    Input:
        chunk (dict): a chunk.
        chunk_filter (dict): {field: expected}, where expected is a string
            (the field must start with it) or None (the field must be empty).
    Output:
        bool: True if every field matches.
    Example:
        >>> matches_filter({"document": "RMF", "chapter": "Capítulo 3.13. Del RESICO"},
        ...                {"document": "RMF", "chapter": "Capítulo 3.13."})
        True
        >>> matches_filter({"document": "LISR", "chapter": None},
        ...                {"document": "LISR", "chapter": None})
        True
    """
    for field, expected in chunk_filter.items():
        # .get(): RMF chunks have no "article" and law chunks have no
        # "subsection"; a missing field counts as empty (None).
        value = chunk.get(field)

        if expected is None:
            if value is not None:
                return False
        else:
            if value is None or not value.startswith(expected):
                return False
    return True


def chunks_of_topic(chunks, topic):
    """
    Collects the chunks that belong to a topic (match ANY of its filters).

    Input:
        chunks (list[dict]): all chunks (laws + RMF).
        topic (dict): one entry of TOPICS.
    Output:
        list[dict]: the topic's chunks, in corpus order.
    Example:
        >>> len(chunks_of_topic(chunks, TOPICS[0]))   # salarios
        7
    """
    selected = []
    for chunk in chunks:
        for chunk_filter in topic["filters"]:
            if matches_filter(chunk, chunk_filter):
                selected.append(chunk)
                break  # already selected; don't add it twice
    return selected


def pick_chunks_per_topic(chunks, topics, seed):
    """
    Stratified sampling: picks `quota` different chunks from each topic.

    One random generator is used for all topics, in the order of TOPICS, so
    the same seed + same chunks + same TOPICS always give the same picks.

    Input:
        chunks (list[dict]): all chunks.
        topics (list[dict]): TOPICS.
        seed (int): random seed.
    Output:
        list[tuple[str, dict]]: (topic name, chunk) pairs.
    Raises:
        ValueError: if a topic has fewer chunks than its quota (that would
            need two questions from one chunk; better to fix the quota).
    Example:
        >>> picks = pick_chunks_per_topic(chunks, TOPICS, 42)
        >>> len(picks)
        80
    """
    # random.Random(seed) has its OWN seed, independent of other random code.
    generator = random.Random(seed)

    picks = []
    for topic in topics:
        candidates = chunks_of_topic(chunks, topic)
        if len(candidates) < topic["quota"]:
            raise ValueError(
                f"Topic '{topic['name']}' has {len(candidates)} chunks "
                f"but its quota is {topic['quota']}"
            )
        # sample() picks without repetition: never the same chunk twice.
        for chunk in generator.sample(candidates, topic["quota"]):
            picks.append((topic["name"], chunk))
    return picks


def main():
    """
    Generates every question and saves them to OUTPUT_PATH.

    Input: none (uses the configuration above).
    Output: none (writes a JSONL file and prints progress + cost).
    """
    # Safety: the generated questions are reviewed by hand. Running again
    # would overwrite that work with DIFFERENT questions (LLMs are not
    # deterministic) and spend money. Delete the file on purpose to rerun.
    if OUTPUT_PATH.exists():
        print(f"{OUTPUT_PATH} already exists. Delete it first if you really want to regenerate.")
        return

    all_chunks = load_chunks(LAWS_CHUNKS_PATH) + load_chunks(RMF_CHUNKS_PATH)
    picks = pick_chunks_per_topic(all_chunks, TOPICS, SEED)
    print(f"Picked {len(picks)} chunks. Generating with {MODEL}...")

    # load_dotenv() copies .env into the environment so OpenAI() finds
    # OPENAI_API_KEY without the key being written in the code.
    load_dotenv()
    client = OpenAI()

    questions = []
    total_input_tokens = 0
    total_output_tokens = 0

    for number, (topic_name, chunk) in enumerate(picks, start=1):
        generated = generate_question(client, MODEL, chunk)

        questions.append({
            "id": f"gen-{number:03d}",  # :03d -> 3 digits: gen-001, gen-002...
            "question": generated["question"],
            "answer": generated["answer"],
            # Stable source (article/rule), not chunk_id: it survives
            # changes to the chunking in Phase 4. A list, because some
            # questions may have more than one valid source.
            "sources": [source_label(chunk)],
            "topic": topic_name,
            "answerable": True,
            # Traceability: where and how the question was made.
            "origin": "generated",
            "chunk_id": chunk["chunk_id"],
            "model_used": generated["model_used"],
            "word_overlap": round(word_overlap(generated["question"], chunk["text"]), 2),
        })
        total_input_tokens += generated["input_tokens"]
        total_output_tokens += generated["output_tokens"]
        print(f"  [{number}/{len(picks)}] {source_label(chunk)}: {generated['question']}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        for question in questions:
            file.write(json.dumps(question, ensure_ascii=False) + "\n")

    cost = (total_input_tokens * PRICE_INPUT + total_output_tokens * PRICE_OUTPUT) / 1_000_000
    average_overlap = sum(q["word_overlap"] for q in questions) / len(questions)
    print(f"\nTokens: {total_input_tokens} in, {total_output_tokens} out. Estimated cost: ${cost:.4f}")
    print(f"Average word overlap: {average_overlap:.2f}")
    print(f"Saved {len(questions)} questions -> {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
