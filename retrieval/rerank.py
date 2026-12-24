"""
rerank.py — Phase 4 (Improvements): reorder the embedding top-20 with an LLM (listwise).

Module (not a script), used by evaluate_retrieval.py --method rerank.

Why: embeddings are a bi-encoder: each text is squeezed into one vector
SEPARATELY, before the question is known, so a key detail can get lost.
A reranker reads the question and the chunks TOGETHER. It is too slow and
expensive for 1,860 chunks, so it works in two stages:
    1. embeddings bring the top CANDIDATES (cheap filter);
    2. the LLM picks the k most useful among them (precise order).

Ceiling: Recall@20 of embeddings = 80.5% (handwritten 65%). The reranker
only reorders what arrived, so it can never go above that.

Listwise = all candidates in ONE call (cheap, the LLM compares them with
each other). Known risk: position bias (LLMs tend to prefer what they read
first). The candidates go in embedding order, which is a sensible prior.
"""

import json
import time

from search import search, source_label


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

CANDIDATES = 20  # chunks the embeddings bring for the LLM to reorder

RERANK_MODEL = "gpt-6-luna"

# USD per 1M tokens, same source as eval/compare_generators.py (2026-12-15).
# Unverified estimate.
PRICE_INPUT = 0.10
PRICE_OUTPUT = 0.50

RERANK_PROMPT_TEMPLATE = """Eres un experto en legislación fiscal mexicana para personas físicas.
Abajo hay una PREGUNTA y {number_of_fragments} FRAGMENTOS legales numerados.
Elige los {k} fragmentos más útiles para responder la pregunta, del más útil al menos útil.

Un fragmento es útil si:
1. Contiene la respuesta en sí (la cifra, el plazo, la tasa o la condición que se pregunta),
   no solo el mismo tema.
2. Es la regla ORIGINAL: prefiere el artículo o regla que establece la obligación o el
   beneficio sobre los fragmentos que solo lo citan ("para efectos del artículo...").
3. Cambia la respuesta: incluye una regla que exceptúe, limite o facilite lo que dice otra.

Responde solo con JSON, con este formato exacto (números de fragmento, sin repetir):
{{"ranking": [3, 1, 7, 12, 5]}}

PREGUNTA:
{question}

FRAGMENTOS:
{fragments}"""


# ---------------------------------------------------------------------------
# Functions
# ---------------------------------------------------------------------------

def format_fragments(candidates):
    """
    Numbers the candidate chunks so the LLM can answer with numbers.

    Input:
        candidates (list[tuple[dict, float]]): output of search(), best first.
    Output:
        str: "[1] LISR 151\\n<text>\\n\\n[2] RMF 3.17.4\\n<text>..." (numbers start at 1).
    Example:
        >>> print(format_fragments([({"document": "LISR", "article": "151", "text": "Artículo 151. ..."}, 0.6)]))
        [1] LISR 151
        Artículo 151. ...
    """
    blocks = []
    for number, (chunk, score) in enumerate(candidates, start=1):
        blocks.append(f"[{number}] {source_label(chunk)}\n{chunk['text']}")
    return "\n\n".join(blocks)


def clean_ranking(raw_ranking, number_of_candidates):
    """
    Keeps only the valid fragment numbers of the LLM's ranking.

    Valid = a whole number from 1 to number_of_candidates, seen for the first
    time. Anything else (0, 25, "3", a repeated 7) is dropped.

    Input:
        raw_ranking (list): what the LLM returned in "ranking".
        number_of_candidates (int): how many fragments it was shown.
    Output:
        list[int]: valid numbers, in the LLM's order.
    Example:
        >>> clean_ranking([7, 2, 7, 25, 0, 3], 20)
        [7, 2, 3]
    """
    valid_numbers = []
    for number in raw_ranking:
        # isinstance(number, bool) is excluded because in Python True is also an int.
        is_whole_number = isinstance(number, int) and not isinstance(number, bool)
        if is_whole_number and 1 <= number <= number_of_candidates and number not in valid_numbers:
            valid_numbers.append(number)
    return valid_numbers


def rerank(client, question, candidates, k):
    """
    Asks the LLM to pick the k most useful candidates, in order.

    If the LLM returns fewer than k valid numbers, the missing places are
    filled with the remaining candidates in embedding order. That is NOT
    silent: "filled" counts them, and the evaluator reports the total.

    Input:
        client (openai.OpenAI): API client.
        question (str): the user's question.
        candidates (list[tuple[dict, float]]): embedding top-CANDIDATES, best first.
        k (int): how many chunks to return.
    Output:
        tuple:
            top_chunks (list[tuple[dict, float]]): k (chunk, cosine score) in the
                LLM's order. The score is still the embedding cosine (kept for
                reference); the ORDER is what the LLM decided.
            info (dict): "ranking" (valid numbers), "filled" (int),
                "model_used", "input_tokens", "output_tokens", "cost_usd", "seconds".
    Example:
        >>> top_chunks, info = rerank(client, "¿Puedo deducir el funeral de mi mamá?", candidates, 5)
        >>> [source_label(chunk) for chunk, score in top_chunks][0], info["filled"]
        ('LISR 151', 0)
    """
    prompt = RERANK_PROMPT_TEMPLATE.format(
        number_of_fragments=len(candidates),
        k=k,
        question=question,
        fragments=format_fragments(candidates),
    )

    start = time.perf_counter()
    response = client.chat.completions.create(
        model=RERANK_MODEL,
        messages=[{"role": "user", "content": prompt}],
        # JSON mode: the API guarantees the reply is valid JSON.
        response_format={"type": "json_object"},
    )
    seconds = time.perf_counter() - start

    parsed = json.loads(response.choices[0].message.content)
    # Fail loud: without a list there is no ranking at all to work with.
    if not isinstance(parsed.get("ranking"), list):
        raise ValueError(f"Reranker reply without a 'ranking' list: {parsed}")

    valid_numbers = clean_ranking(parsed["ranking"], len(candidates))[:k]

    # Fragment numbers start at 1; list positions start at 0, hence "- 1".
    top_chunks = []
    for number in valid_numbers:
        top_chunks.append(candidates[number - 1])

    # Fill the missing places with the best remaining candidates (embedding order).
    filled = 0
    for candidate in candidates:
        if len(top_chunks) == k:
            break
        if candidate not in top_chunks:
            top_chunks.append(candidate)
            filled += 1

    input_tokens = response.usage.prompt_tokens
    output_tokens = response.usage.completion_tokens
    info = {
        "ranking": valid_numbers,
        "filled": filled,
        "model_used": response.model,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cost_usd": (input_tokens * PRICE_INPUT + output_tokens * PRICE_OUTPUT) / 1_000_000,
        "seconds": round(seconds, 3),
    }
    return top_chunks, info


def rerank_search(client, question, question_vector, matrix, chunks, k):
    """
    Two-stage retrieval: embedding top-CANDIDATES, then the LLM picks the k best.

    Input:
        client (openai.OpenAI): API client.
        question (str): the question text (the LLM reads it).
        question_vector (np.ndarray): its normalized embedding (for search()).
        matrix (np.ndarray): normalized chunk vectors.
        chunks (list[dict]): chunk i belongs to row i of matrix.
        k (int): how many chunks to return.
    Output:
        tuple: (top_chunks, info), as in rerank(). top_chunks has the same shape
        as search(), so the rest of the pipeline does not change.
    Example:
        >>> top_chunks, info = rerank_search(client, question, question_vector, matrix, chunks, 5)
        >>> len(top_chunks)
        5
    """
    candidates = search(question_vector, matrix, chunks, CANDIDATES)
    return rerank(client, question, candidates, k)
