# Experiments

Every experiment of the project: what was tried, why, the numbers, and the decision. All of them use the same frozen eval set (`eval/questions/eval_set.jsonl`, 102 questions: 67 generated + 20 hand-written answerable, 15 unanswerable). Results live in `eval/results/`.

**How to read the numbers.**
- Each answerable question is worth about 1.15 points.
- Generation, reranking and judging are not deterministic.
- So differences of 2–3 points are treated as noise.
- An improvement is adopted only when it clearly beats that, or when it meets a criterion fixed **before** running.

---

## Summary: end-to-end configurations

Correctness graded by the judge v4 (validated against blind human labels: 19/20, see [Judge](#3-correctness-judge)).

| Configuration | Correct (all / hand-written) | Wrong | False "I don't know" | Correct "I don't know" | Latency median / p95 | Cost per question | Folder |
|---|---|---|---|---|---|---|---|
| Embeddings + prompt v1 (baseline) | 54.0% / 30.0% | 10 | 27 (31.0%) | 93.3% | 2.2 s / 5.0 s | $0.00035 | `generation/embeddings_prompt_v1/` |
| Rerank + prompt v1 | 67.8% / 55.0% | 13 | 10 (11.5%) | 93.3% | 7.5 s / 11.4 s | $0.00177 | `generation/rerank_prompt_v1/` |
| Rerank + prompt v2 | 71.3% / 45.0% | 10 | 11 (12.6%) | 93.3% | 7.4 s / 12.4 s | $0.00178 | `generation/rerank_prompt_v2/` |
| Rerank + prompt v3 | 73.6% / 60.0% | 7 | 11 (12.6%) | 93.3% | 7.8 s / 11.9 s | $0.00180 | `generation/rerank_prompt_v3/` |
| Rerank + prompt v3, run 2 | 72.4% / 50.0% | 7 | 12 (13.8%) | 93.3% | 7.5 s / 12.9 s | $0.00180 | `generation/rerank_prompt_v3_run2/` |
| **Large embeddings + rerank + prompt v3 (deployed)** | **75.9% / 70.0%** | 10 | **6 (6.9%)** | 93.3% | 8.2 s / 13.1 s | $0.00190 | `generation/rerank_large_prompt_v3/` |
| Large embeddings + rerank + prompt v3, run 2 | 78.2% / 70.0% | 9 | 5 (5.7%) | 93.3% | 7.9 s / 14.1 s | $0.00190 | `generation/rerank_large_prompt_v3_run2/` |

The "Wrong" column is the judge's count, and it overcounts: a blind review confirmed only 13 of the 33 "wrong" verdicts of the four v3 runs (see [Relabeling](#relabeling-the-judges-wrong-verdicts)).

---

## 1. Retrieval

Metric: **Recall@5**, the share of the 87 answerable questions with at least one expected source in the top 5 chunks. No LLM judge is involved.

| Method | Recall@5 (all / generated / hand-written) | Decision | Results |
|---|---|---|---|
| Embeddings | 63.2% / 70.1% / 40.0% | Baseline | `retrieval/embeddings.json` |
| Hybrid (BM25 + embeddings) | 65.5% / 76.1% / 30.0% | **Not adopted** | `retrieval/hybrid.json` |
| LLM reranker | 80.5% / 85.1% / 65.0% | **Adopted** | `retrieval/rerank.json` |
| Large embeddings + LLM reranker | **95.4% / 97.0% / 90.0%** | **Adopted** | `retrieval/rerank_large.json` |

### Embeddings (baseline)
- `text-embedding-3-small` (1,536 dims), exact cosine search with NumPy over 1,860 chunks.
- Only the chunk text is embedded, without headings.

### Hybrid search: not adopted ([commit](https://github.com/JosueVP17/rag-sat/commit/f859d0c095fc5fa6b9cfbffe93111df14135b80e))
- **Hypothesis:** exact word matching (BM25) recovers what embeddings miss: article numbers, legal terms.
- **Change:**
  - Embeddings top 20 and BM25 top 20 (`rank-bm25`), fused with Reciprocal Rank Fusion (k = 60).
  - Tokens are lowercased and stripped of accents; identifiers like `113-E` stay whole.
- **Result:**
  - +2.3 points overall (8 questions gained, 6 lost), which is within noise.
  - It gained only on generated questions, which copy words from their chunk (exactly what BM25 rewards).
  - On hand-written questions it fell 40% → 30%, also within noise.
- **Decision:** no evidence of improvement for real users, so the extra dependency isn't worth it.

### LLM reranker: adopted ([commit](https://github.com/JosueVP17/rag-sat/commit/07f30ca59df73a2c15b2043d353ac537d712d910))
- **Hypothesis:** embeddings summarize the question and each chunk *separately*; a model that reads them *together* orders better.
- **Measured first:** the ceiling. Recall@20 = 80.5%, so a perfect reordering of the top 20 could gain about 17 points.
- **Change:** embeddings top 20, then `gpt-6-luna` picks and orders the 5 most useful in one call (listwise). The prompt is [below](#reranker).
- **Result:**
  - 80.5%, reaching the ceiling (15 questions gained, 0 lost).
  - Hand-written questions: 40% → 65%.
  - Cost: +$0.0011 and about +5 s per question.
  - 2 questions needed missing places filled in embedding order.
- **Decision:** adopted; a correct tax answer matters more than a fast one.

### Large embeddings: adopted
- **Hypothesis:** the reranker only reorders the embedding top 20, so a better embedding model raises its ceiling (Recall@20).
- **Change:** `text-embedding-3-large` (3,072 dims) instead of `-small`, same chunks in the same order (`build_index.py --model large` checks it). Re-indexing cost $0.14; the index grows from 16.5 MB to 23 MB.
- **Step 1, retrieval** (`retrieval/compare_embeddings.py`, `retrieval/embeddings_small_vs_large.json`):
  - Criterion fixed before running: Recall@20 ≥ 74/87 (+4 questions) and hand-written questions not lower.
  - Recall@20: 70/87 (80.5%) → **84/87 (96.6%)**; hand-written 13/20 → 19/20. 15 questions gained, 1 lost. Passed.
  - Without reranker, Recall@5: 63.2% → 79.3%. With reranker: 80.5% → **95.4%**.
- **Step 2, end to end** (rerank + prompt v3 + judge):
  - First run: +2 correct, false "I don't know" 11 → 6, but judge-counted wrong answers 7 → 10.
  - Rule fixed before the second run: summing 2 runs per model, large needs correct ≥ small and wrong ≤ small + 2.
  - Judge counts over 2 runs: correct 127 → 134, wrong 14 → 19. **Failed** on wrong answers.
- **Why the result was questioned:** 17 of large's 19 "wrong" answers had the right source in the top 5, and reading cases showed the judge penalizing true details. The "wrong" label had never been validated (the human sample had none).
- **Step 3, relabeling** ([below](#relabeling-the-judges-wrong-verdicts)): with the reviewed labels, correct 131 → 145 and wrong 7 → 6. **Passed.**
- **Decision:** adopted. The same rule was applied; only the measurement of "wrong" was corrected, for both models alike.

---

## 2. Generation prompt

Model `gpt-6-luna` in JSON mode, reading the 5 retrieved chunks, each labeled like `[LISR 93]`. `PROMPT_VERSION` lives in `generation/pipeline.py`.

### v1: one citation list per answer ([commit](https://github.com/JosueVP17/rag-sat/blob/72b7091ccb2a657856bad41f907204996e44aba4/generation/generate_answers.py))
- **Format:** `{"answer": "...", "citations": [...], "abstained": bool}`.
- **Rules:**
  - Use only what the fragments say explicitly.
  - Abstain strictly if they don't contain the answer.
  - Cite exact labels.
  - Mention a fragment that changes or makes an exception to another.
  - At most 4 sentences.
- **Problem:** nobody could tell which sentence came from which source.

### v2: citations per sentence ([commit](https://github.com/JosueVP17/rag-sat/blob/8344e66676cc2393ec1b574ba0eb7a7b132f86fa/generation/generate_answers.py))
- **Change:** `{"sentences": [{"text", "citations"}], "abstained"}`. Every sentence with a fact must cite; only connectors may go without.
- **Why:** to measure **faithfulness** sentence by sentence (see [faithfulness judge](#faithfulness-judge)).
- **Result:**
  - 71.3% correct, 10 wrong.
  - 90.6% of sentences supported by their citations; 83.1% of answers fully supported.
  - **6 of the 10 wrong answers were fully faithful.** They cited real rules accurately, but the rules didn't apply to the person's case.

### v3: relevance rule, deployed ([commit](https://github.com/JosueVP17/rag-sat/commit/9a1bcf8a5edfd39ab47d2848fa970cc7a9bb8511))
- **Hypothesis:** the remaining errors are *relevance* errors, not hallucinations.
- **Change:**
  - Before using a fragment, check that it applies to the person's situation (income regime, residence).
  - If no applicable fragment has the answer, abstain.
- **Adoption criterion, fixed before running:** wrong answers 10 → ≤ 7 **and** false abstentions 11 → ≤ 15.
- **Result:**
  - Wrong answers 7 ✅, false abstentions 11 ✅.
  - 73.6% correct (hand-written: 60%).
  - **7 of 7 wrong answers were fully faithful.**
- **Decision:** adopted, because it met the pre-registered criterion. The evidence is weak: it passed exactly at the limit, and 15 verdicts changed in both directions between v2 and v3.

---

## 3. Correctness judge

`gpt-5.4-mini-2026-03-17`:
- A different model from the generator, to avoid self-preference.
- A dated snapshot, so it doesn't change under the project.

It compares each answer with the reference answer and labels it `correcta` / `incompleta` / `incorrecta`. Abstentions are decided by code, not by the LLM.

| Version | Idea | Agreement with 20 reference labels | Problem | Results |
|---|---|---|---|---|
| v1 | Reference only; `{"label", "reason"}` | 14/20 | Called omissions "wrong"; punished true details the reference left out | `judge/v1.json` |
| v2 | + legal text of the expected sources | 13/20 | Its reasoning said one thing and its label another | `judge/v2.json` |
| v3 | Only lists false claims and omissions; code decides the label | 14/20 | Took "omissions" from the legal text, not the reference | `judge/v3.json` |
| **v4** | **Reasons first, then labels**; the reference is authoritative, legal text only checks extra details | **16/20** | — | `generation/*/graded.json` |

- **Why v1 failed.** The model generates token by token and wrote the label *before* its reason, so it committed to a verdict without reasoning. v1–v3 graded the baseline answers and were iterated in one session; only v4 is in the code ([commit](https://github.com/JosueVP17/rag-sat/commit/43e4422967c32a306e088fb854cd6419aa1b91b9)).
- **Caveat of the table.** The 20 reference labels were written by Claude, and v2–v4 were designed looking at those same cases, so the agreement is optimistic (`judge/validation_claude.json`).

### Human validation of the judge v4 ([commit](https://github.com/JosueVP17/rag-sat/commit/9b3b0919e63eda173e36fde9f61586a1e13e5478))
- **Cases:**
  - 20 answers of the deployed system (v3), picked at random with seed 42.
  - The 20 cases above were excluded.
  - Labeled by hand **blind** to the judge's verdict (`eval/validate_judge_human.py`).
- **Result:**
  - **19/20 agreement**, and all 19 answers the judge called correct were confirmed.
  - The one disagreement (gen-070) was the judge being stricter. The answer said contributions are "updated" but omitted the update period, which was the point of the question.
- **Limits:**
  - 19/19 implies a precision of about 84% or more (rule of three), not 100%.
  - The random sample had no wrong answers, so it validates the "correct" label, not error detection.
- Results: `judge/validation_human.json`.

### Relabeling the judge's "wrong" verdicts
- **Cases:** all 33 answers the judge v4 labeled `incorrecta` in the four v3 runs (small and large embeddings, 2 runs each).
- **Method:**
  - Shuffled with seed 42; model and judge verdict hidden.
  - Relabeled by Claude with the judge's rubric, reading the legal text of the expected **and** the cited sources.
  - The judge only sees the expected sources, so it can't verify a true detail taken from another article.
- **Result:**
  - Only **13 of 33** confirmed as wrong. 15 were correct and 5 incomplete.
  - Small: 7 wrong of 14. Large: 6 wrong of 19.
  - Typical judge error: a true detail that the reference answer leaves out, called "false".
- **Flag:** the reference for hw-017 (a late-filing fine, $2,050–$25,360, CFF 82-I-a) looks wrong. CFF 82-I-d ($20,790–$41,590) covers late electronic filing. Those 4 answers were kept as wrong, and the eval set was not changed.
- **Limits:**
  - LLM labels, not human.
  - Claude had already read some of these cases together with their verdicts.
  - Only the "wrong" label was reviewed. The "correct" label was validated by a human (19/20).
- Results: `judge/incorrect_relabel.json`.

### Faithfulness judge
- Same model.
- One call per answered question: the numbered sentences, and the text of the chunks each one cites.
- Verdict per sentence: `respaldada` (supported) / `no_respaldada` / `sin_dato` (connector without facts).
- It checks "does the cited chunk say this?", not "does this rule apply to the case". That is why faithful-but-wrong answers exist.

---

## 4. Current prompts (full text)

The prompts are in **Spanish** on purpose: that is the exact text the models receive, and the corpus and users are Spanish-speaking. The source of truth is the code; these copies match commit `6cb5c1a`.

### Generation (v3)
`generation/pipeline.py` → `SYSTEM_PROMPT`. The user message is `Fragmentos:` + the 5 labeled chunks + `Pregunta:` + the question.

```text
Eres un asistente fiscal para personas físicas en México.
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
{"sentences": [{"text": "...", "citations": ["..."]}], "abstained": false}
```

### Reranker
`retrieval/rerank.py` → `RERANK_PROMPT_TEMPLATE` (`{k}` = 5, `{number_of_fragments}` = 20).

```text
Eres un experto en legislación fiscal mexicana para personas físicas.
Abajo hay una PREGUNTA y {number_of_fragments} FRAGMENTOS legales numerados.
Elige los {k} fragmentos más útiles para responder la pregunta, del más útil al menos útil.

Un fragmento es útil si:
1. Contiene la respuesta en sí (la cifra, el plazo, la tasa o la condición que se pregunta),
   no solo el mismo tema.
2. Es la regla ORIGINAL: prefiere el artículo o regla que establece la obligación o el
   beneficio sobre los fragmentos que solo lo citan ("para efectos del artículo...").
3. Cambia la respuesta: incluye una regla que exceptúe, limite o facilite lo que dice otra.

Responde solo con JSON, con este formato exacto (números de fragmento, sin repetir):
{"ranking": [3, 1, 7, 12, 5]}

PREGUNTA:
{question}

FRAGMENTOS:
{fragments}
```

### Correctness judge (v4)
`eval/judge_answers.py` → `JUDGE_PROMPT_TEMPLATE`.

```text
Eres un evaluador de un asistente fiscal mexicano.
Compara la RESPUESTA DEL ASISTENTE contra la RESPUESTA DE REFERENCIA.

La RESPUESTA DE REFERENCIA es la correcta y MANDA. Es un resumen: usa el TEXTO LEGAL
(al final) SOLO para comprobar si un detalle extra del asistente es verdadero. Si el
texto legal parece decir otra cosa que la referencia (por ejemplo, una regla de la
RMF que cambia lo que dice la ley), sigue la referencia.

Primero razona, respondiendo en este orden:
  1. ¿La respuesta del asistente AFIRMA algo falso? (contradice la referencia, el
     texto legal no lo respalda, o aplica una regla que no corresponde al caso).
     Decir lo mismo con otras palabras (término legal en vez de coloquial) NO es falso.
     Un detalle extra que el texto legal respalda NO es falso.
  2. Si no hay nada falso: ¿OMITE algo de la REFERENCIA (no del texto legal) que
     cambiaría lo que el usuario debe hacer?

Después elige la etiqueta según tu razonamiento:
  - "incorrecta" si en el paso 1 encontraste algo falso.
  - "incompleta" si no hay nada falso, pero en el paso 2 encontraste una omisión.
  - "correcta" si no hay nada falso ni omisiones.

Responde solo con JSON, con este formato exacto (el razonamiento va PRIMERO):
{"reasoning": "paso 1: ... paso 2: ...", "label": "correcta"}

PREGUNTA:
{question}

RESPUESTA DE REFERENCIA:
{expected_answer}

RESPUESTA DEL ASISTENTE:
{answer}

TEXTO LEGAL DE LAS FUENTES ESPERADAS:
{source_texts}
```

### Faithfulness judge
`eval/judge_faithfulness.py` → `FAITHFULNESS_PROMPT_TEMPLATE`.

```text
Eres un verificador de citas de un asistente fiscal mexicano.
Abajo están las ORACIONES de una respuesta, cada una con las etiquetas que cita, y el
TEXTO de esos fragmentos citados. Revisa cada oración SOLO contra el texto de los
fragmentos que ella misma cita. No uses tu conocimiento propio: aunque una oración
sea verdadera, si sus fragmentos citados no lo dicen, NO está respaldada.

Para cada oración, primero razona en una oración y luego elige el veredicto:
- "respaldada": los fragmentos que cita lo dicen (con las mismas u otras palabras).
- "no_respaldada": sus fragmentos no lo dicen, lo contradicen, o la oración tiene un
  dato (cifra, plazo, tasa, condición o regla) y no cita ningún fragmento.
- "sin_dato": es solo un conector sin datos (por ejemplo "Hay dos casos:").

Responde solo con JSON, con este formato exacto, una entrada por oración y en orden
(el razonamiento va ANTES del veredicto):
{"sentences": [{"number": 1, "reasoning": "...", "verdict": "respaldada"}]}

ORACIONES:
{sentences}

TEXTO DE LOS FRAGMENTOS CITADOS:
{fragments}
```
