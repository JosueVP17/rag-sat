"""
generate_answers.py — Phase 3 (Baseline): question -> top-5 chunks -> LLM answer.

For EVERY question of the eval set (answerable AND unanswerable):
    1. Embed the question and retrieve the top-k chunks (retrieval/search.py).
    2. Build the prompt: rules + the k chunks, each with its label ("[LISR 113-E]").
    3. Ask the LLM for JSON: {"answer": ..., "citations": [...], "abstained": ...}.
    4. Save the answer, what was retrieved, latency, tokens and cost.

This script does NOT grade the answers. judge_answers.py does that later,
so the grading can be changed and re-run without paying for generation again
(and without the answers changing between gradings).

Retrieval method (--method), the same options as evaluate_retrieval.py:
    embeddings (default): Phase 3 baseline, search().
    rerank:               Phase 4, embedding top-20 reordered by an LLM (rerank.py).
The reranker's time and cost are counted as part of retrieval.

Output: one file per method (one line per question):
    embeddings -> eval/results/generated_answers.jsonl
    rerank     -> eval/results/generated_answers_rerank.jsonl
The script refuses to overwrite it: delete it on purpose to regenerate.

Usage (from the project root, after build_index.py and build_eval_set.py):
    uv run python generation/generate_answers.py
    uv run python generation/generate_answers.py --method rerank
"""

import argparse
import json
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

# search.py lives in retrieval/, a different folder. Python only finds
# modules in the folder of the script it runs (generation/), so we add
# retrieval/ to the list of folders where Python looks for imports.
RETRIEVAL_DIR = Path(__file__).resolve().parent.parent / "retrieval"
sys.path.append(str(RETRIEVAL_DIR))

from rerank import rerank_search  # noqa: E402
from search import embed_questions, load_index, search, source_label  # noqa: E402


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

EVAL_SET_PATH = Path("eval/eval_set.jsonl")
# One output file per retrieval method, so one run never overwrites another.
OUTPUT_PATHS = {
    "embeddings": Path("eval/results/generated_answers.jsonl"),
    "rerank": Path("eval/results/generated_answers_rerank.jsonl"),
}

MODEL = "gpt-6-luna"
K = 5  # same k as the retrieval baseline (Recall@5)

# Prices in USD per 1M tokens (input, output), same source as
# eval/compare_generators.py (checked 2026-12-15). Unverified estimate.
PRICE_INPUT = 0.10
PRICE_OUTPUT = 0.50

SYSTEM_PROMPT = """Eres un asistente fiscal para personas físicas en México.
Respondes preguntas usando SOLO los fragmentos legales que te da el usuario.

Reglas:
1. Usa únicamente información que esté EXPLÍCITA en los fragmentos.
   No uses tu conocimiento propio, aunque creas saber la respuesta.
2. Si los fragmentos no contienen la respuesta de forma explícita, abstente:
   "abstained": true, "citations": [] y en "answer" explica en una oración
   que no encontraste la respuesta en los fragmentos.
3. Cita cada fragmento que uses con su etiqueta EXACTA, la que aparece entre
   corchetes (por ejemplo "LISR 113-E" o "RMF 3.13.7"). No cites nada más.
4. Si un fragmento cambia, exceptúa o facilita lo que dice otro (por ejemplo,
   una regla de la RMF que libera de una obligación de la ley), menciónalo.
5. Responde en español sencillo, en máximo 4 oraciones.

Responde solo con JSON, con este formato exacto:
{"answer": "...", "citations": ["..."], "abstained": false}"""


# ---------------------------------------------------------------------------
# Functions
# ---------------------------------------------------------------------------

def load_eval_set(path):
    """
    Reads every question of the eval set (answerable and unanswerable).

    Input:
        path (Path): e.g. Path("eval/eval_set.jsonl").
    Output:
        list[dict]: the questions, in file order.
    Example:
        >>> len(load_eval_set(EVAL_SET_PATH))
        102
    """
    questions = []
    with open(path, encoding="utf-8") as file:
        for raw_record in file:
            questions.append(json.loads(raw_record))
    return questions


def format_context(top_chunks):
    """
    Turns the retrieved chunks into the text the LLM reads.

    Each chunk starts with its label in brackets, so the LLM can cite it
    exactly as the eval set writes sources ("LISR 113-E").

    Input:
        top_chunks (list[tuple[dict, float]]): output of search().
    Output:
        str: the chunks, separated by a blank line.
    Example:
        >>> print(format_context([({"document": "LISR", "article": "93", "text": "Artículo 93.- ..."}, 0.61)]))
        [LISR 93]
        Artículo 93.- ...
    """
    blocks = []
    for chunk, score in top_chunks:
        blocks.append(f"[{source_label(chunk)}]\n{chunk['text']}")
    return "\n\n".join(blocks)


def build_messages(question, top_chunks):
    """
    Builds the messages for the chat API: rules (system) + chunks and question (user).

    Input:
        question (str): the user's question.
        top_chunks (list[tuple[dict, float]]): output of search().
    Output:
        list[dict]: [{"role": "system", ...}, {"role": "user", ...}].
    Example:
        >>> build_messages("¿Pago ISR por mi aguinaldo?", top_chunks)[1]["content"][:12]
        'Fragmentos:\\n'
    """
    user_content = f"Fragmentos:\n\n{format_context(top_chunks)}\n\nPregunta: {question}"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def generate_answer(client, model, question, top_chunks):
    """
    Asks the LLM to answer one question using only the given chunks.

    Input:
        client (openai.OpenAI): API client (reads OPENAI_API_KEY).
        model (str): e.g. "gpt-6-luna".
        question (str): the user's question.
        top_chunks (list[tuple[dict, float]]): output of search().
    Output:
        dict with keys:
            "answer" (str), "citations" (list[str]), "abstained" (bool): what the LLM wrote.
            "model_requested", "model_used" (str): alias vs exact version (reproducibility).
            "input_tokens", "output_tokens" (int): to compute the cost.
            "generation_seconds" (float): time of the API call.
    Example:
        >>> result = generate_answer(client, "gpt-6-luna", "¿Pago ISR por mi aguinaldo?", top_chunks)
        >>> result["citations"], result["abstained"]
        (['LISR 93'], False)
    """
    # perf_counter(): a clock made for measuring durations (not the date).
    start = time.perf_counter()
    response = client.chat.completions.create(
        model=model,
        messages=build_messages(question, top_chunks),
        # JSON mode: the API guarantees the reply is valid JSON.
        response_format={"type": "json_object"},
    )
    generation_seconds = time.perf_counter() - start

    parsed = json.loads(response.choices[0].message.content)

    # Fail loud: JSON mode guarantees valid JSON, NOT these keys. A missing
    # key would otherwise become a silent wrong value in the metrics.
    for key in ["answer", "citations", "abstained"]:
        if key not in parsed:
            raise ValueError(f"LLM reply without '{key}': {parsed}")

    return {
        "answer": parsed["answer"],
        "citations": parsed["citations"],
        "abstained": parsed["abstained"],
        "model_requested": model,
        "model_used": response.model,
        "input_tokens": response.usage.prompt_tokens,
        "output_tokens": response.usage.completion_tokens,
        "generation_seconds": generation_seconds,
    }


def cost_usd(input_tokens, output_tokens):
    """
    Computes the cost of one generation call.

    Input:
        input_tokens, output_tokens (int).
    Output:
        float: cost in USD.
    Example:
        >>> cost_usd(1_000_000, 0)
        0.1
    """
    return (input_tokens * PRICE_INPUT + output_tokens * PRICE_OUTPUT) / 1_000_000


def main():
    """
    Answers every eval question and saves the results.

    Input: none (uses the configuration above).
    Output: none (writes the method's file in OUTPUT_PATHS and prints a short summary).
    """
    # argparse reads options from the command line: --method rerank.
    parser = argparse.ArgumentParser(description="Answer every eval question.")
    parser.add_argument("--method", choices=["embeddings", "rerank"], default="embeddings")
    method = parser.parse_args().method
    output_path = OUTPUT_PATHS[method]

    # Same rule as generate_questions.py: never overwrite results by accident.
    if output_path.exists():
        raise FileExistsError(f"{output_path} already exists. Delete it on purpose to regenerate.")

    matrix, chunks, index_info = load_index()
    questions = load_eval_set(EVAL_SET_PATH)
    print(f"{len(questions)} questions, index with {len(chunks)} chunks, model {MODEL}, method {method}")

    load_dotenv()
    client = OpenAI()

    results = []
    for number, question in enumerate(questions, start=1):
        # Retrieval, timed per question (one embedding call each) so the
        # latency is the one a real user would feel: retrieval + generation.
        start = time.perf_counter()
        question_vector = embed_questions(client, index_info["model_requested"], [question["question"]])[0]
        rerank_cost = 0.0
        if method == "rerank":
            top_chunks, rerank_info = rerank_search(client, question["question"], question_vector,
                                                    matrix, chunks, K)
            rerank_cost = rerank_info["cost_usd"]
        else:
            top_chunks = search(question_vector, matrix, chunks, K)
        retrieval_seconds = time.perf_counter() - start

        generated = generate_answer(client, MODEL, question["question"], top_chunks)

        results.append({
            "id": question["id"],
            "method": method,
            "origin": question["origin"],
            "topic": question["topic"],
            "answerable": question["answerable"],
            # .get(): only unanswerable questions have "type" and "trap_sources".
            "type": question.get("type"),
            "question": question["question"],
            "expected_answer": question["answer"],
            "expected_sources": question["sources"],
            "trap_sources": question.get("trap_sources", []),
            "retrieved": [
                {"chunk_id": chunk["chunk_id"], "source": source_label(chunk), "score": round(score, 4)}
                for chunk, score in top_chunks
            ],
            "answer": generated["answer"],
            "citations": generated["citations"],
            "abstained": generated["abstained"],
            "model_requested": generated["model_requested"],
            "model_used": generated["model_used"],
            "input_tokens": generated["input_tokens"],
            "output_tokens": generated["output_tokens"],
            # Total cost of answering this question: generation + reranker (0 without it).
            "cost_usd": cost_usd(generated["input_tokens"], generated["output_tokens"]) + rerank_cost,
            "rerank_cost_usd": rerank_cost,
            "retrieval_seconds": round(retrieval_seconds, 3),
            "generation_seconds": round(generated["generation_seconds"], 3),
            "latency_seconds": round(retrieval_seconds + generated["generation_seconds"], 3),
        })
        print(f"  [{number}/{len(questions)}] {question['id']} abstained={generated['abstained']} "
              f"citations={generated['citations']}")

    # Written only at the end (all or nothing): a crash in question 80 leaves
    # no half file that judge_answers.py could mistake for a full run.
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as file:
        for result in results:
            file.write(json.dumps(result, ensure_ascii=False) + "\n")

    total_cost = sum(result["cost_usd"] for result in results)
    abstentions = sum(1 for result in results if result["abstained"])
    print(f"\nAbstained in {abstentions}/{len(results)} questions, total cost ${total_cost:.4f}")
    print(f"Saved -> {output_path}")


if __name__ == "__main__":
    main()
