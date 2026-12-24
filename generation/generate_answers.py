"""
generate_answers.py — question -> top-5 chunks -> LLM answer with citations per sentence.

For EVERY question of the eval set (answerable AND unanswerable):
    1. Embed the question and retrieve the top-k chunks (search.py, or rerank.py).
    2. Build the prompt: rules + the k chunks, each with its label ("[LISR 113-E]").
    3. Ask the LLM for JSON: {"sentences": [{"text", "citations"}], "abstained"}.
    4. Save the answer, what was retrieved, latency, tokens and cost.

This script does NOT grade the answers. judge_answers.py (correctness) and
judge_faithfulness.py (every sentence backed by its citations) do that later,
so the grading can change and run again while the answers stay fixed.

Retrieval method (--method), the same options as evaluate_retrieval.py:
    embeddings (default): Phase 3 baseline, search().
    rerank:               Phase 4 (adopted), embedding top-20 reordered by an LLM.
The reranker's time and cost are counted as part of retrieval.

Output: eval/results/answers_<method>_<PROMPT_VERSION>.jsonl, one line per
question; e.g. answers_rerank_v2.jsonl. The script refuses to overwrite it.
(Older prompt-v1 files keep their first names: generated_answers.jsonl and
generated_answers_rerank.jsonl.)

Usage (from the project root, after build_index.py and build_eval_set.py):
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
RESULTS_DIR = Path("eval/results")

# v1 (Phase 3): {"answer", "citations", "abstained"}: one citation list for
#     the whole answer, so nobody knew which sentence came from which source.
# v2 (Phase 5): every sentence brings its own citations, so faithfulness can
#     be checked sentence by sentence.
# v3 (Phase 5): v2 + a relevance rule: use a fragment only if it applies to
#     the person's situation (regime, type of income); if none applies, abstain.
#     Target: answers faithful to a rule that does not apply (hw-005).
#     Adoption criterion, fixed BEFORE running (vs reranker + v2):
#     incorrect 10 -> 7 or fewer, AND false abstentions 11 -> 15 or fewer.
PROMPT_VERSION = "v3"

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
2. Escribe la respuesta como una lista de oraciones. Cada oración que tenga un
   dato (cifra, plazo, tasa, condición o regla) lleva en "citations" la etiqueta
   EXACTA de el o los fragmentos que la respaldan, la que aparece entre corchetes
   (por ejemplo "LISR 113-E" o "RMF 3.13.7"). Solo una oración sin datos (por
   ejemplo "Hay dos casos:") puede ir con "citations": [].
3. Antes de usar un fragmento, verifica que APLICA a la situación de la persona
   de la pregunta: su régimen o tipo de ingreso (sueldos, RESICO, arrendamiento,
   actividad empresarial, etc.) y su caso (por ejemplo, residente en México o en
   el extranjero). Un fragmento que habla del mismo tema pero de otra situación
   NO responde la pregunta.
4. Si ningún fragmento aplicable contiene la respuesta de forma explícita,
   abstente: "abstained": true y una sola oración, sin citas, que diga que no
   encontraste la respuesta en los fragmentos.
5. Si un fragmento cambia, exceptúa o facilita lo que dice otro (por ejemplo,
   una regla de la RMF que libera de una obligación de la ley), menciónalo.
6. Responde en español sencillo, en máximo 4 oraciones.

Responde solo con JSON, con este formato exacto:
{"sentences": [{"text": "...", "citations": ["..."]}], "abstained": false}"""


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


def check_sentences(sentences):
    """
    Fails loud if the LLM's "sentences" do not have the expected shape.

    JSON mode guarantees valid JSON, NOT this structure. A sentence without
    "citations" would otherwise look like "a sentence with no source" and
    silently distort the faithfulness metric.

    Input:
        sentences: what the LLM returned in "sentences".
    Output:
        None. Raises ValueError if something is wrong.
    Example:
        >>> check_sentences([{"text": "Está exenta.", "citations": ["LISR 93"]}])   # no error
        >>> check_sentences([{"text": "Está exenta."}])
        ValueError: Sentence without a 'citations' list: {'text': 'Está exenta.'}
    """
    if not isinstance(sentences, list) or len(sentences) == 0:
        raise ValueError(f"'sentences' must be a non-empty list: {sentences}")
    for sentence in sentences:
        if not isinstance(sentence, dict) or not isinstance(sentence.get("text"), str):
            raise ValueError(f"Sentence without a 'text' string: {sentence}")
        if not isinstance(sentence.get("citations"), list):
            raise ValueError(f"Sentence without a 'citations' list: {sentence}")


def all_citations(sentences):
    """
    Joins the citations of every sentence, without repeats, in order of appearance.

    Kept so the correctness judge and the "cita correcta" metric work the same
    as with prompt v1 (one list for the whole answer).

    Input:
        sentences (list[dict]): [{"text": ..., "citations": [...]}, ...].
    Output:
        list[str]: e.g. ["LISR 93", "RMF 3.11.1"].
    Example:
        >>> all_citations([{"text": "a", "citations": ["LISR 93"]}, {"text": "b", "citations": ["LISR 93", "RMF 3.11.1"]}])
        ['LISR 93', 'RMF 3.11.1']
    """
    citations = []
    for sentence in sentences:
        for citation in sentence["citations"]:
            if citation not in citations:
                citations.append(citation)
    return citations


def generate_answer(client, model, question, top_chunks):
    """
    Asks the LLM to answer one question using only the given chunks,
    with the citations of every sentence.

    Input:
        client (openai.OpenAI): API client (reads OPENAI_API_KEY).
        model (str): e.g. "gpt-6-luna".
        question (str): the user's question.
        top_chunks (list[tuple[dict, float]]): output of search() or rerank_search().
    Output:
        dict with keys:
            "sentences" (list[dict]): [{"text", "citations"}], as the LLM wrote them.
            "answer" (str): the sentences joined into one text.
            "citations" (list[str]): all citations of the answer (all_citations()).
            "abstained" (bool).
            "model_requested", "model_used" (str): alias vs exact version (reproducibility).
            "input_tokens", "output_tokens" (int): to compute the cost.
            "generation_seconds" (float): time of the API call.
    Example:
        >>> result = generate_answer(client, "gpt-6-luna", "¿La prima vacacional paga impuestos?", top_chunks)
        >>> result["sentences"][0]
        {'text': 'La prima vacacional está exenta hasta 15 días de salario mínimo.', 'citations': ['LISR 93']}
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

    # Fail loud: a missing key would otherwise become a silent wrong value in the metrics.
    for key in ["sentences", "abstained"]:
        if key not in parsed:
            raise ValueError(f"LLM reply without '{key}': {parsed}")
    check_sentences(parsed["sentences"])

    texts = []
    for sentence in parsed["sentences"]:
        texts.append(sentence["text"])

    return {
        "sentences": parsed["sentences"],
        "answer": " ".join(texts),
        "citations": all_citations(parsed["sentences"]),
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

    Input: none (uses the configuration above and --method).
    Output: none (writes answers_<method>_<PROMPT_VERSION>.jsonl and prints a short summary).
    """
    # argparse reads options from the command line: --method rerank.
    parser = argparse.ArgumentParser(description="Answer every eval question.")
    parser.add_argument("--method", choices=["embeddings", "rerank"], default="embeddings")
    method = parser.parse_args().method
    output_path = RESULTS_DIR / f"answers_{method}_{PROMPT_VERSION}.jsonl"

    # Same rule as generate_questions.py: never overwrite results by accident.
    if output_path.exists():
        raise FileExistsError(f"{output_path} already exists. Delete it on purpose to regenerate.")

    matrix, chunks, index_info = load_index()
    questions = load_eval_set(EVAL_SET_PATH)
    print(f"{len(questions)} questions, index with {len(chunks)} chunks, model {MODEL}, "
          f"method {method}, prompt {PROMPT_VERSION}")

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
            "prompt_version": PROMPT_VERSION,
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
            "sentences": generated["sentences"],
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
    # no half file that a judge could mistake for a full run.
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
