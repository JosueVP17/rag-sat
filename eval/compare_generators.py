"""
compare_generators.py — Phase 2 (Eval set): compare two LLMs as question generators.

Experiment: generate one question from the SAME 5 chunks with each model,
then compare them by hand (quality) and with numbers (word overlap with
the chunk, tokens, cost). Results are saved so the comparison can be
reviewed later.

Usage (from the project root, after running the ingestion scripts):
    uv run python eval/compare_generators.py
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

CHUNKS_PATH = Path("data/processed/chunks_laws.jsonl")
OUTPUT_PATH = Path("eval/results/generator_comparison.json")

MODELS = ["gpt-5.4-mini-2026-03-17", "gpt-6-luna"]

# Prices in USD per 1M tokens (input, output), from public pricing pages
# checked on 2026-12-15. gpt-6-luna has no official rate card; its numbers
# are an unverified estimate.
PRICES = {
    "gpt-5.4-mini-2026-03-17": (0.75, 4.50),
    "gpt-6-luna": (0.10, 0.50),
}

NUMBER_OF_CHUNKS = 5
SEED = 42  # fixed seed: the same 5 chunks every time the script runs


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
    """
    chunks = []
    with open(path, encoding="utf-8") as file:
        for raw_record in file:
            chunks.append(json.loads(raw_record))
    return chunks


def pick_test_chunks(chunks, how_many, seed):
    """
    Picks random chunks from LISR Título IV (personas físicas), always the
    same ones for the same seed.

    Input:
        chunks (list[dict]): all law chunks.
        how_many (int): number of chunks to pick.
        seed (int): random seed.
    Output:
        list[dict]: the picked chunks.
    Example:
        >>> [source_label(c) for c in pick_test_chunks(chunks, 2, 42)]
        ['LISR 100', 'LISR 152']   # always the same pair for seed 42
    """
    candidates = []
    for chunk in chunks:
        if chunk["document"] == "LISR" and chunk["title"] and chunk["title"].startswith("TÍTULO IV"):
            candidates.append(chunk)

    # random.Random(seed) is a random generator with its OWN seed, so it
    # does not depend on (or change) any other random code.
    generator = random.Random(seed)
    return generator.sample(candidates, how_many)


def cost_usd(model, input_tokens, output_tokens):
    """
    Computes the cost of a call from its tokens.

    Input:
        model (str): a key of PRICES.
        input_tokens, output_tokens (int).
    Output:
        float: cost in USD.
    Example:
        >>> cost_usd("gpt-5.4-mini-2026-03-17", 1_000_000, 0)
        0.75
    """
    input_price, output_price = PRICES[model]
    return (input_tokens * input_price + output_tokens * output_price) / 1_000_000


def main():
    """
    Runs the comparison, saves the results and prints a summary.

    Input: none (uses the configuration above).
    Output: none (writes a JSON file and prints to the console).
    """
    # load_dotenv() copies the variables in .env into the environment, so
    # OpenAI() finds OPENAI_API_KEY without writing the key in the code.
    load_dotenv()
    client = OpenAI()

    chunks = pick_test_chunks(load_chunks(CHUNKS_PATH), NUMBER_OF_CHUNKS, SEED)

    results = []
    for chunk in chunks:
        for model in MODELS:
            generated = generate_question(client, model, chunk)
            generated["source"] = source_label(chunk)
            generated["chunk_id"] = chunk["chunk_id"]
            generated["word_overlap"] = round(word_overlap(generated["question"], chunk["text"]), 2)
            generated["cost_usd"] = cost_usd(model, generated["input_tokens"], generated["output_tokens"])
            results.append(generated)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(results, file, ensure_ascii=False, indent=2)

    # Side-by-side view, grouped by chunk.
    for chunk in chunks:
        print(f"\n=== {source_label(chunk)} ({chunk['chunk_id']})")
        for result in results:
            if result["chunk_id"] == chunk["chunk_id"]:
                print(f"  [{result['model_requested']}] overlap={result['word_overlap']}")
                print(f"     P: {result['question']}")
                print(f"     R: {result['answer']}")

    print("\n=== Summary per model")
    for model in MODELS:
        model_results = [result for result in results if result["model_requested"] == model]
        average_overlap = sum(result["word_overlap"] for result in model_results) / len(model_results)
        total_cost = sum(result["cost_usd"] for result in model_results)
        print(f"  {model}: model_used={model_results[0]['model_used']}, "
              f"average overlap={average_overlap:.2f}, cost=${total_cost:.4f}")

    print(f"\nSaved -> {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
