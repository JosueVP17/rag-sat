# Flujo de datos

Cómo viajan los datos por el proyecto. Se actualiza en cada commit.

---

## Vista general (estado actual)

```
LEYES (formato Cámara de Diputados)
data/CFF.pdf ─────────┐                              ┌─> processed/CFF.jsonl ──┐
                      ├──> ingestion/extract_laws.py ┤                         ├──> ingestion/chunk_laws.py ──> processed/chunks_laws.jsonl
data/Ley del ISR.pdf ─┘                              └─> processed/LISR.jsonl ─┘

RMF (formato Diario Oficial, la estructura va en la fuente)
data/Resolución Miscelánea Fiscal 2026.pdf ──> ingestion/extract_rmf.py ──> processed/RMF_lines.jsonl ──> ingestion/chunk_rmf.py ──> processed/chunks_rmf.jsonl

EVAL SET (Fase 2)
processed/chunks_laws.jsonl ─┐
                             ├──> eval/generate_questions.py ──(usa)──> eval/question_generator.py ──> API OpenAI (gpt-6-luna)
processed/chunks_rmf.jsonl ──┘              │
                                            └──> eval/generated_questions.jsonl  (80 preguntas crudas, para revisar a mano)
                                                        │
                         eval/review_questions.py (export → revisión en CSV → import)
                                                        │
                                            eval/reviewed_questions.jsonl (67) ─┐
                       eval/handwritten_questions.jsonl (20, escritas a mano) ──┼──> eval/build_eval_set.py ──> eval/eval_set.jsonl (102, CONGELADO)
                      eval/unanswerable_questions.jsonl (15, sin respuesta) ────┘

processed/chunks_laws.jsonl ──> eval/compare_generators.py ──(usa)──> eval/question_generator.py
                                            └──> eval/results/generator_comparison.json  (experimento: qué modelo genera)

RETRIEVAL (Fase 3)
processed/chunks_laws.jsonl ─┐
                             ├──> retrieval/build_index.py ──> API OpenAI (text-embedding-3-small)
processed/chunks_rmf.jsonl ──┘              └──> processed/index/ (embeddings.npy + chunks.jsonl + index_info.json)
                                                        │
eval/eval_set.jsonl ──> retrieval/evaluate_retrieval.py ──(usa)──> retrieval/search.py ──> eval/results/retrieval_baseline.json
                                    └──(--method hybrid, usa)──> retrieval/hybrid.py (BM25 + RRF) ──> eval/results/retrieval_hybrid.json  (Fase 4, NO adoptado)
                                    └──(--method rerank, usa)──> retrieval/rerank.py (top-20 + gpt-6-luna) ──> eval/results/retrieval_rerank.json  (Fase 4, ADOPTADO)

GENERACIÓN (Fase 3)
eval/eval_set.jsonl ──> generation/generate_answers.py ──(usa)──> retrieval/search.py (top-5)
                                    ├──> API OpenAI (gpt-6-luna, modo JSON)
                                    └──> eval/results/generated_answers.jsonl (102 respuestas, SIN calificar)
                                                        │
processed/index/chunks.jsonl (texto legal) ──> eval/judge_answers.py ──> API OpenAI (gpt-5.4-mini, juez v4)
                                                        └──> eval/results/generation_baseline.json (métricas + veredictos)

Con --method rerank (Fase 4): generate_answers.py usa rerank.py → generated_answers_rerank.jsonl
                              judge_answers.py                      → generation_rerank.json

CITAS POR ORACIÓN (Fase 5, prompt v2)
generate_answers.py --method rerank ──> eval/results/answers_rerank_v2.jsonl  (cada oración con sus citas)
generate_answers.py --method rerank ──> eval/results/answers_rerank_v3.jsonl  (v2 + regla de pertinencia, ADOPTADO)
        ├──> eval/judge_answers.py --answers <archivo>       ──> graded_answers_rerank_v2.json       (corrección, juez v4)
        │        └──> eval/validate_judge_human.py export|compare ──> judge_validation_human.json (juez v4 vs humano)
        └──> eval/judge_faithfulness.py --answers <archivo>  ──> faithfulness_answers_rerank_v2.json (fidelidad por oración)
                    (lee también processed/index/chunks.jsonl y, si existe, graded_*.json para el diagnóstico)

API (Fase 6): el pipeline vive en UN solo lugar, generation/pipeline.py (answer_question)
                              ┌──> generation/generate_answers.py  (eval: recorre las 102 preguntas)
generation/pipeline.py ◄──usa─┤
   (usa search.py + rerank.py)└──> api/app.py  (POST /ask: una pregunta del usuario)
                                         │
cliente HTTP ── {"question"} ──> api/app.py ──> {"sentences", "abstained", "sources", "latency_seconds"}

UI (Fase 6): un solo servicio sirve la página y la API
navegador ── GET / ──> api/app.py ──> api/static/index.html ── carga ──> /static/app.js
                                                                              │
                                    app.js ── fetch POST /ask ──> api/app.py ─┘ (dibuja oraciones, citas y fuentes)

DOCKER (Fase 6): una imagen con API + UI + índice; la key entra al correr
pyproject.toml + uv.lock + retrieval/ + generation/ + api/ + processed/index/ ──> docker build ──> imagen rag-sat
.env (OPENAI_API_KEY) ──> docker run --env-file .env -p 8000:8000 rag-sat ──> contenedor (uvicorn en 0.0.0.0:8000)

DEPLOY (Fase 6): Render construye la misma imagen desde GitHub
git push (main) ──> GitHub JosueVP17/rag-sat ──> Render (Dockerfile) ──> https://rag-sat.onrender.com
                     secrets de Render: OPENAI_API_KEY (+ DAILY_QUESTION_LIMIT opcional) ──┘   (uvicorn en $PORT = 10000)
```

(`processed/` = `data/processed/`, ignorado por git porque se regenera, **excepto `processed/index/`** (~16.5 MB: `embeddings.npy` 11.4 MB, `chunks.jsonl` 5.1 MB, `index_info.json`). El índice sí va en git desde la Fase 6 para que la imagen Docker, el deploy y el CI usen **exactamente** el índice que midió el eval. Costo: git guarda cada versión del binario para siempre (+11 MB por reconstrucción), aceptable porque se reconstruye rara vez.)

Orden de ejecución: `extract_laws.py` → `chunk_laws.py` y `extract_rmf.py` → `chunk_rmf.py`. Cada `chunk_*` lee lo que escribe su `extract_*`. `chunk_rmf.py` además **importa** funciones de `chunk_laws.py` (`group_paragraphs_into_parts`, `approx_tokens`, `MAX_TOKENS`, `DEROGATED_BODY`) para que los dos corpus se partan igual.

Los archivos se llaman `*_laws.py` y no `chunk.py`, porque Python 3.12 trae un módulo estándar llamado `chunk`, y un `import chunk` podría cargar el equivocado.

---

## `ingestion/extract_laws.py`: PDF → texto limpio por página

**Entrada:** los PDFs de leyes que publica la Cámara de Diputados.
**Salida:** un archivo `.jsonl` por ley, con una línea JSON por página:

```json
{"document": "CFF", "page": 2, "text": "III. Contribuciones de mejoras son..."}
```

### Recorrido de los datos dentro del archivo

1. **`main()`** recorre la lista `DOCUMENTS` (configuración: ID, archivo y título de cada ley).
2. Por cada ley llama a **`extract_document(pdf_path, title)`**:
   - Abre el PDF con PyMuPDF.
   - Por cada página obtiene el texto crudo (`page.get_text()`) y se lo pasa a `clean_page`.
   - Devuelve una lista de diccionarios `{"page", "text", "removed_lines"}`.
3. **`clean_page(raw_text, title)`** procesa una página línea por línea:
   - Quita los espacios sobrantes (`strip`).
   - Borra **la primera** línea igual al título de la ley, que es la del encabezado. Las demás apariciones se conservan, porque son texto real (portada, decretos).
   - Borra las líneas que coinciden con algún patrón de `HEADER_PATTERNS`, usando **`is_header_line(line)`**.
   - Cuenta cuántas líneas borró y devuelve `(texto_limpio, número_borradas)`.
4. **`save_jsonl(...)`** escribe la lista de páginas en `data/processed/<ID>.jsonl`. El conteo `removed_lines` no se guarda; solo sirve para los chequeos.
5. Dos chequeos de calidad, que solo imprimen en consola:
   - **(a) `pages_with_unexpected_removals`**: páginas donde no se borraron exactamente 6 líneas. Detecta si se borró de más o de menos.
   - **(b) `repeated_lines`**: líneas que quedaron en más del 30% de las páginas. Detecta encabezados que se escaparon (se borró de menos) y no depende de los patrones.

### Decisiones y por qué

| Decisión | Por qué |
|---|---|
| Borrar por contenido (regex de la línea completa), no por posición | Si una página tiene un encabezado de otro tamaño, borrar por posición elimina ley en silencio. |
| `^...$` en cada patrón | Así no se borra una línea de ley que solo *contiene* esas palabras. |
| Título: solo la primera aparición por página | El título aparece también dentro del texto (portada y transitorios). |
| Guardar por página, no todo junto | Se conserva el número de página para la metadata de las citas. |
| JSONL | Se lee línea por línea y se inspecciona en cualquier editor. |
| Notas de reforma todavía en el texto | Se extraen como metadato al momento de partir en chunks por artículo. |
| RMF fuera de este script | Tiene otro formato (Diario Oficial) y necesita su propio limpiador. |

### Resultado actual

- CFF: 377 páginas. (a) 0 anomalías. (b) solo `I.`, que es un número de fracción (falso positivo).
- LISR: 313 páginas. (a) 0 anomalías. (b) solo `I.`, `II.` y `III.` (falsos positivos).

---

## `ingestion/chunk_laws.py`: texto limpio → chunks por artículo

**Entrada:** `data/processed/CFF.jsonl` y `LISR.jsonl` (una página por línea).
**Salida:** `data/processed/chunks_laws.jsonl`, con un chunk por línea:

```json
{"chunk_id": "LISR-93-0", "document": "LISR", "article": "93", "part": 0,
 "pages": [121, 122, 123],
 "title": "TÍTULO IV DE LAS PERSONAS FÍSICAS", "chapter": null, "section": null,
 "reform_notes": ["Párrafo reformado DOF 18-11-2015"],
 "text": "Artículo 93. No se pagará el impuesto sobre la renta por..."}
```

### Recorrido de los datos dentro del archivo

1. **`main()`** recorre `DOCUMENTS`. Cada ley trae su `end_marker`, la línea donde empieza el material excluido.
2. **`load_lines(id, end_marker)`** lee las páginas y devuelve una lista de pares `(página, línea)`. Se detiene en el `end_marker` (CFF: `TRANSITORIOS`; LISR: `DISPOSICIONES DE VIGENCIA TEMPORAL…`).
3. **`split_into_articles(lines)`** recorre las líneas con un pequeño "estado":
   - Si una línea coincide con `HEADING_START` ("TÍTULO IV", "Sección Primera"), lee el bloque del título hasta la línea vacía y actualiza `headings` con **`update_headings`**. Un título nuevo borra el capítulo y la sección; un capítulo nuevo borra la sección. Las líneas del título **no** entran al artículo.
   - Si una línea coincide con `ARTICLE_START`, abre un artículo nuevo con su número y una **copia** de los `headings` actuales.
   - Las demás líneas se agregan al artículo abierto. Lo que viene antes del primer artículo (portada) se descarta.
4. **`make_chunks(id, articles)`**, por cada artículo:
   - **`separate_reform_notes`** saca las líneas con "DOF dd-mm-aaaa" y las pasa a `reform_notes`.
   - **`build_paragraphs`** une las líneas en párrafos: la línea vacía separa párrafos y dentro de un párrafo las líneas se unen con un espacio. Guarda las páginas de cada párrafo.
   - **`is_derogated`**: si el cuerpo es solo "Se deroga.", el artículo se salta.
   - **`group_paragraphs_into_parts`**: junta párrafos hasta `MAX_TOKENS` (2,000 aproximados; `approx_tokens` = caracteres // 4). Mide el texto **ya unido**.
   - Arma un chunk por parte, con `chunk_id = DOC-ARTÍCULO-PARTE`.
5. **`save_jsonl`** escribe todos los chunks.
6. Chequeos (solo imprimen):
   - **(a) `unrecognized_article_lines`**: líneas "Artículo + dígito" que el patrón estricto no acepta. Detecta sufijos desconocidos ("-Quinquies").
   - **(b) `duplicated_numbers`**: números de artículo repetidos.
   - **(c)** Artículos partidos en varias partes, solo informativo.
   - **(d)** Chunks que pasan `MAX_TOKENS`; mide el texto final.
   - **(e) `unrecognized_heading_lines`**: líneas con palabra de título que el patrón estricto no acepta.
   - **(f)** Artículos sin `title`.

### Decisiones y por qué

| Decisión | Por qué |
|---|---|
| Excluir transitorios y vigencia temporal | Repiten números de artículo, se citarían mal y son raros para personas físicas. |
| Patrón estricto (número + sufijos enumerados + `.` o `.-`) + chequeo amplio | Lo estricto evita confundir referencias con inicios; lo amplio hace visibles los sufijos desconocidos. |
| Notas detectadas por "DOF dd-mm-aaaa" | Su redacción varía mucho; la fecha es lo constante. |
| Saltar artículos derogados | No tienen contenido legal; solo meten ruido al retrieval. |
| Un chunk por artículo; partir por párrafo solo si pasa 2,000 tokens | Es el baseline. Partir por fracción es un experimento de la Fase 4. |
| `MAX_TOKENS = 2000` provisional | El límite real depende del modelo de embeddings (Fase 3). |
| Títulos/capítulos/secciones como metadatos, no en el texto | Antes quedaban pegados al final del artículo anterior. Usarlos en el embedding es un experimento de la Fase 4. |
| No borrar todo lo que esté en mayúsculas | "TABLA MENSUAL" y "TABLA ANUAL" son parte de la ley (Art. 96). |

### Resultado actual

- CFF: 421 artículos (1o a 263), 83 derogados, 359 chunks; 19 artículos partidos.
- LISR: 236 artículos (1 a 215), 12 derogados, 258 chunks; 23 artículos partidos.
- Total: 617 chunks. Los chequeos (a), (b), (d), (e) y (f) solo muestran casos esperados (referencias y notas).

### Limitaciones conocidas

- El bloque "DISPOSICIONES GENERALES" sin palabra clave (LISR, al inicio de algunos Títulos) queda en el texto del artículo anterior.
- `approx_tokens` es una estimación; el conteo real se hace con el tokenizer del modelo en la Fase 3.
- En `reform_notes` no queda registrado a qué fracción o párrafo se refiere cada nota.

---

## `ingestion/extract_rmf.py`: PDF de la RMF → líneas con estilo

**Por qué un extractor aparte:** en la RMF la estructura está marcada por la **fuente**, y el texto plano la pierde:

| Estilo | Qué es |
|---|---|
| negrita | número de regla ("2.4.12."), nombre de la regla, headings, números de fracción |
| cursiva | fundamento legal ("CFF 27, RCFF 22") |
| normal | texto de la regla |

**Entrada:** el PDF de la RMF.
**Salida:** `data/processed/RMF_lines.jsonl`, una línea JSON por línea del PDF:

```json
{"page": 82, "block": 2051, "style": "bold", "text": "2.4.12."}
```

### Recorrido de los datos

1. **`extract_lines`** abre el PDF con `page.get_text("dict")`, que devuelve bloques → líneas → *spans* (pedazos de texto con una sola fuente).
   - `block` es un contador global: dos líneas con el mismo número pertenecen al mismo bloque. PyMuPDF agrupa en un bloque las líneas que van juntas, normalmente un párrafo o un título.
   - **`line_style(spans)`** asigna el estilo de **más de la mitad de los caracteres** de la línea, para que una palabra suelta en cursiva no cambie el estilo de toda la línea.
   - **`is_header_line`** quita "DIARIO OFICIAL" y la fecha ("Domingo 28 de diciembre de 2025"), por contenido.
2. **`save_jsonl`** escribe las líneas.
3. Chequeos: **(a)** páginas donde no se borraron exactamente 2 líneas de encabezado; **(b)** líneas repetidas en más del 30% de las páginas.

Resultado: 666 páginas, 40,951 líneas. (a) 0 anomalías; (b) solo números de fracción (I., II., III., IV.).

---

## `ingestion/chunk_rmf.py`: líneas con estilo → chunks por regla

**Estructura de una regla** (el nombre va ANTES del número):

```
CFF 27, RCFF 22                               [cursiva]  fundamento de la regla ANTERIOR
Capítulo 2.5. De los avisos en el RFC         [negrita]  heading (opcional, en otro bloque)
Inscripción en el RFC de personas físicas...  [negrita]  NOMBRE de la regla
2.4.12.                                       [negrita]  NÚMERO, solo en su línea
Para los efectos del artículo 27 del CFF...   [normal]   texto
CFF 27, LISR 113-E                            [cursiva]  fundamento de ESTA regla
```

**Salida:** `data/processed/chunks_rmf.jsonl`:

```json
{"chunk_id": "RMF-2.1.4-0", "document": "RMF", "rule": "2.1.4",
 "rule_name": "Opción para que las personas físicas consideren como domicilio fiscal su casa habitación",
 "part": 0, "pages": [17],
 "title": "Título 2. Código Fiscal de la Federación", "chapter": "Capítulo 2.1. Disposiciones generales",
 "section": null, "subsection": null,
 "legal_basis": "CFF 10",
 "text": "Opción para que las personas físicas...\n\nPara los efectos del artículo 10 del CFF..."}
```

### Recorrido de los datos

1. **`load_lines`** lee `RMF_lines.jsonl`.
2. **`cut_body`** se queda con el cuerpo: desde "Título 1." **en negrita** (el índice también lo menciona, pero en fuente normal) hasta "Transitorios".
3. **`split_into_rules`**:
   - Con **`is_rule_number`** encuentra los números de regla. Exige **dos señales**: la regex `^\d+(\.\d+){1,4}\.$` (de 2 a 5 niveles, sola en su línea) **y** negrita.
   - Con **`find_name_start`** encuentra el nombre: camina hacia atrás desde el número tomando líneas en negrita **del mismo bloque**. Los headings también van en negrita, pero están centrados y PyMuPDF los pone en otros bloques.
   - La región de una regla va del número hasta donde empieza el nombre de la siguiente.
   - **`split_trailing_headings`** separa, al final de la región, los headings (Título/Capítulo/Sección/Subsección), que aplican a las reglas **siguientes**.
   - **`apply_headings`** actualiza los headings vigentes: un heading nuevo borra los niveles de abajo, y las líneas siguientes en negrita continúan su nombre.
   - En las líneas propias de la regla, la cursiva va a `basis_lines` y lo demás a `text_lines`.
4. **`make_chunks`**:
   - **`build_paragraphs`** arma los párrafos por bloque: las líneas del mismo bloque se unen con un espacio.
   - El **nombre** va como primer párrafo del texto (es parte de la regla y ayuda al embedding) y también como metadato `rule_name`.
   - Se saltan las reglas derogadas y se parte por párrafo con **`group_paragraphs_into_parts`** (importada de `chunk_laws.py`).
5. Chequeos:
   - **(a)** líneas que parecen número de regla pero no van en negrita: deberían ser referencias.
   - **(b)** números duplicados.
   - **(c)** reglas sin nombre.
   - **(d)** nombres de más de 300 caracteres (¿heading pegado?). Se revisaron a mano: son 9 nombres reales y largos.
   - **(e)** reglas sin fundamento.
   - **(f)** líneas que no están en negrita dentro de un heading.
   - **(g)** reglas partidas o chunks demasiado grandes.
   - **(h)** reglas sin Capítulo.

### Decisiones y por qué

| Decisión | Por qué |
|---|---|
| Usar la fuente (negrita/cursiva) en vez de líneas vacías | La hipótesis "el título empieza tras la línea vacía" falló en ~45% de las reglas al verificarla. |
| Número de regla = sola en su línea + negrita | Las referencias que quedan solas en un renglón van en fuente normal o en cursiva. Con ambas señales: 1,208 reglas y 0 duplicados. |
| Nombre de la regla = negritas del mismo bloque antes del número | Separa el nombre de los headings, que también van en negrita. |
| Nombre dentro del texto del chunk | Es parte de la regla (lo publica el SAT), no un heading estructural. |
| `legal_basis` como metadato | Conecta cada regla con la ley ("RMF 2.4.12 → CFF 27"). |
| Reusar funciones de `chunk_laws.py` | Los dos corpus se parten con el mismo criterio, lo que permite comparar en el eval. |

### Resultado actual

- 1,208 reglas (1.1 a 12.3.18), 0 derogadas, 1,243 chunks; 24 reglas partidas.
- (a) 32 referencias, como se esperaba. (b) y (c): ninguno. (d) 9 nombres largos pero reales. (e) 2 reglas sin fundamento (1.3 y 9.1.10). Al revisarlas, su texto termina sin cursiva, así que sí parecen no tenerlo. (f) ninguna línea. (g) 0 chunks pasan el límite. (h) 82 reglas sin Capítulo, todas de 2 niveles ("7.1"), que cuelgan directo del Título.

### Limitaciones conocidas

- El Glosario (páginas 1–8, definiciones de siglas como "CFDI" o "RFC") no se incluye todavía.
- Si el nombre de una regla cruzara de bloque o de página, se cortaría. El chequeo (c) lo detectaría como regla sin nombre o con un nombre raro.

---

## `eval/question_generator.py`: un chunk → una pregunta (piezas reutilizables)

No es un script: es un **módulo** con las piezas que usan `compare_generators.py` y `generate_questions.py`. Así el prompt vive en un solo lugar, y los dos scripts generan exactamente igual.

### Recorrido de los datos

1. **`source_label(chunk)`** arma la fuente estable: `"LISR 113-E"` (ley + artículo) o `"RMF 3.13.1"` (RMF + regla).
2. **`build_prompt(chunk)`** rellena `PROMPT_TEMPLATE` con la fuente y el texto del chunk.
3. **`generate_question(client, model, chunk)`** llama a la API de OpenAI en **modo JSON** (la API garantiza que la respuesta es JSON válido) y devuelve:
   ```json
   {"question": "...", "answer": "...", "model_requested": "gpt-6-luna",
    "model_used": "<versión exacta que reporta la API>", "input_tokens": 812, "output_tokens": 64}
   ```
4. **`word_overlap(question, chunk_text)`** mide qué fracción de las palabras de la pregunta (de 4 letras o más, con **`words_of`**) también aparece en el chunk. Va de 0 a 1, y más bajo es mejor.

### Decisiones y por qué

| Decisión | Por qué |
|---|---|
| Regla 2 del prompt: lenguaje cotidiano, no copiar | Si la pregunta copia palabras del chunk, el retrieval la encuentra fácil y el Recall sale inflado (brecha de vocabulario). |
| Regla 4 del prompt: pregunta autocontenida | En la primera prueba salió "¿…con **esta opción**?". Un usuario real no pregunta así, y la pregunta filtra la fuente. |
| Guardar `model_used` | Un alias como `gpt-6-luna` puede apuntar a otra versión en el futuro; así queda registro de cuál generó cada pregunta. |
| `word_overlap` como métrica | Es un número que detecta preguntas que copian la ley, sin tener que leerlas todas. |

---

## `eval/compare_generators.py`: experimento para elegir el modelo generador

**Entrada:** `chunks_laws.jsonl`. **Salida:** `eval/results/generator_comparison.json`.

1. **`pick_test_chunks`** elige 5 chunks al azar del Título IV de la LISR (semilla 42).
2. Por cada chunk y cada modelo (`gpt-5.4-mini-2026-03-17` y `gpt-6-luna`) llama a `generate_question` y agrega fuente, overlap y costo (**`cost_usd`**).
3. Guarda todo e imprime las preguntas lado a lado más un resumen por modelo.

**Resultado:** se eligió **gpt-6-luna**. Es más concisa, cumplió la regla de autocontenida en 5 de 5 casos (mini falló 1) y cuesta ~6 veces menos ($0.0012 contra $0.0066 por 5 preguntas). Riesgo: su precio es un estimado sin verificar y no tiene versión fechada. Por eso se guarda `model_used`, y el eval final se congela en un archivo.

---

## `eval/generate_questions.py`: chunks → 80 preguntas generadas

**Entrada:** `chunks_laws.jsonl` + `chunks_rmf.jsonl`.
**Salida:** `eval/generated_questions.jsonl`, una pregunta por línea:

```json
{"id": "gen-001", "question": "¿Cuánto me retienen si mi patrón me paga horas extra?",
 "answer": "...", "sources": ["LISR 93"], "topic": "salarios", "answerable": true,
 "origin": "generated", "chunk_id": "LISR-93-0", "model_used": "...", "word_overlap": 0.25}
```

### Recorrido de los datos dentro del archivo

1. **`main()`** revisa si el archivo de salida ya existe. Si existe, se detiene (ver decisiones).
2. **`load_chunks`** lee los dos archivos de chunks y los junta en una sola lista (laws + RMF).
3. **`pick_chunks_per_topic(chunks, TOPICS, SEED)`** hace el **muestreo estratificado**:
   - Recorre `TOPICS` en orden. Cada tema tiene `name`, `quota` y `filters`.
   - **`chunks_of_topic`** junta los chunks del tema: un chunk entra si cumple **cualquiera** de sus filtros.
   - **`matches_filter`** revisa **un** filtro: cada campo debe *empezar con* el texto esperado, o estar vacío si el valor esperado es `None`.
   - Si el tema tiene menos chunks que su cuota, lanza `ValueError` (fail loud).
   - `generator.sample(candidates, quota)` elige `quota` chunks **sin repetir**, con un solo generador `random.Random(SEED)` para todos los temas.
   - Devuelve una lista de pares `(nombre del tema, chunk)`.
4. Por cada par llama a **`generate_question`** (de `question_generator.py`) y arma el registro con fuente estable, tema, `answerable: true` y datos de trazabilidad (`origin`, `chunk_id`, `model_used`, `word_overlap`).
5. Escribe el `.jsonl` e imprime los tokens, el costo estimado y el overlap promedio.

### Reparto (cuotas en `TOPICS`)

| Fuente | Temas y cuotas | Total |
|---|---|---|
| LISR Título IV | salarios 7, act. empresariales 7, RESICO 6, plataformas 4, arrendamiento 5, venta de bienes 6, generales + deducciones + declaración anual 9, intereses/premios/dividendos 4, demás ingresos 2 | 50 |
| RMF (cap. 3.11–3.17, 3.22) | generales PF 3, salarios 2, RESICO 5, arrendamiento 2, venta 2, intereses 1, declaración anual 4, demás ingresos 1 | 20 |
| CFF | Título II derechos y obligaciones 6, medios electrónicos (e.firma, buzón) 2, infracciones (multas) 2 | 10 |

### Decisiones y por qué

| Decisión | Por qué |
|---|---|
| Cuotas por **relevancia**, no proporcionales a los chunks | El eval debe parecerse al usuario real. Al proporcional lo dominaría la RMF, con temas de personas morales y extranjeros. |
| Temas tomados de títulos y capítulos de la ley | Es un criterio externo y objetivo: lo definió el legislador, no nosotros. Reduce el sesgo al elegir. |
| Cuotas escritas en el código | Quedan versionadas y cualquiera puede auditarlas. |
| Prefijo con nombre ("CAPÍTULO I DE LOS INGRESOS POR SALARIOS") | `"CAPÍTULO I"` solo también coincidiría con II, III, IV… |
| Error si cuota > chunks | Bajar la cuota sin avisar cambia la distribución sin que nadie lo note. Dos preguntas del mismo chunk pesan doble. Pasó con salarios (7 chunks, cuota 8), y se ajustó a mano. |
| No sobrescribir la salida | Las preguntas se revisan a mano y el LLM no es determinista: correr de nuevo daría preguntas distintas y borraría la revisión. |
| `sources` como lista | Algunas preguntas tendrán más de una fuente válida (ley + regla RMF). |

### Limitaciones conocidas

- En salarios, RESICO, plataformas y arrendamiento la cuota es igual al total de chunks, así que ahí la semilla no elige nada: se usan todos.
- Cambiar una cuota cambia también los chunks elegidos en los temas **siguientes**, porque comparten el generador. No importa, porque el resultado se congela en un archivo.
- Una pregunta generada tiene **una sola** fuente (su chunk). Si la respuesta también está en otro artículo, hay que agregarlo en la revisión.

---

## `eval/review_questions.py`: revisión humana (JSONL ↔ CSV)

```
generated_questions.jsonl ──(export)──> review/questions_review.csv ──(Excel: tú revisas)──> (import) ──> reviewed_questions.jsonl
```

1. **`export`** (**`export_review_csv`**): por cada pregunta escribe una fila con id, tema, fuentes, overlap, pregunta, respuesta y el **texto del chunk** (con **`load_chunk_texts`**), para verificar la respuesta sin abrir la ley. Las columnas `decision`, `extra_sources` y `notes` quedan vacías.
2. Tú llenas `decision` (aceptar / corregir / descartar) y, si aplica, corriges la pregunta o respuesta y agregas fuentes en `extra_sources` ("LISR 93; RMF 3.11.2").
3. **`import`** (**`import_review_csv`**):
   - **`validate_row`** revisa cada fila: decisión válida, fuentes con formato `LEY id`, nada vacío.
   - Si hay **cualquier** problema, no escribe nada y los lista todos (fail loud).
   - Si todo es válido, parte del registro original, aplica los cambios, suma las fuentes extra (**`split_sources`**), agrega `review` y `review_notes`, y omite las descartadas.

| Decisión | Por qué |
|---|---|
| CSV con `utf-8-sig` | Excel necesita esa marca (BOM) para mostrar acentos. |
| `generated_questions.jsonl` nunca se modifica | Queda la salida cruda del LLM para comparar contra la revisión. |
| No sobrescribir el CSV al exportar | El CSV contiene tu trabajo de revisión. |
| Todo o nada al importar | Un archivo revisado a medias nunca debe convertirse en eval set. |
| CSV temporal (en `.gitignore`, se borró tras importar) | Es 90% copia del texto de los chunks. Las decisiones quedan en `reviewed_questions.jsonl` y los motivos en `review/revision_claude.md`. |

---

## `eval/build_eval_set.py`: 3 archivos → `eval_set.jsonl` (congelado)

**Entrada:** `reviewed_questions.jsonl` (67), `handwritten_questions.jsonl` (20) y `unanswerable_questions.jsonl` (15).
**Salida:** `eval/eval_set.jsonl`, con 102 preguntas. Es el archivo contra el que se mide **todo** desde la Fase 3.

1. **`load_jsonl`** lee y junta los tres archivos.
2. **`corpus_sources`** arma el conjunto de fuentes que existen en el corpus ("LISR 93", "RMF 3.13.7"…).
3. **`check_question`** revisa cada pregunta:
   - Que tenga los campos obligatorios.
   - Si tiene respuesta: que tenga texto de respuesta y fuentes.
   - Si no tiene respuesta: que **no** tenga fuentes.
   - Que cada fuente (y cada `trap_sources`) tenga el formato correcto y **exista en el corpus**.
4. **`main`** busca además ids y textos duplicados. Si hay cualquier problema no escribe nada (fail loud). Si todo pasa, escribe el archivo y un resumen.

### Tipos de pregunta en el eval set

| Origen | Cantidad | Campos propios |
|---|---|---|
| `generated` (gen-…) | 67 | `chunk_id`, `model_used`, `word_overlap`, `review` |
| `handwritten` con respuesta (hw-…) | 20 | respuesta y fuente propuestas por Claude desde el corpus |
| `handwritten` sin respuesta (na-…) | 15 | `answerable: false`, `type` (fuera_del_corpus / casi_respuesta), `trap_sources` |

### Decisiones y por qué

| Decisión | Por qué |
|---|---|
| Chequear que la fuente exista en el corpus | Una fuente mal escrita nunca se puede recuperar, así que el Recall la contaría como fallo para siempre. |
| Regex de fuente que acepta espacio ("CFF 17-H Bis") | El primer chequeo rechazó "17-H Bis", que es una fuente real. |
| `trap_sources` en las casi-respuesta | Permite diagnosticar si falló el retrieval (trajo la trampa) o la generación (usó la memoria). |
| Archivo congelado en git, sin LLM | Las mejoras se comparan contra el mismo conjunto. Si cambia, git lo muestra. |

### Limitaciones conocidas

- La revisión de las 80 generadas la hizo otro Claude y el usuario la aceptó sin revisión propia; está anotado en `review_notes`.
- Las respuestas de las 20 preguntas escritas a mano las propuso Claude desde el corpus.
- El corpus dice "salario mínimo" donde hoy aplica la UMA. El eval sigue al corpus.

---

## `retrieval/build_index.py`: chunks → embeddings (indexado)

**Entrada:** `chunks_laws.jsonl` + `chunks_rmf.jsonl` (1,860 chunks).
**Salida:** `data/processed/index/`:
- `embeddings.npy`: la matriz de 1,860 × 1,536 (una fila por chunk), en float32 (11 MB).
- `chunks.jsonl`: los chunks **en el mismo orden** que las filas. El orden es el único vínculo entre los dos archivos.
- `index_info.json`: modelo pedido y usado, tamaño, tokens, costo, qué texto se embebió y la fecha.

1. **`load_chunks`** junta las leyes y la RMF, conservando el orden.
2. **`embed_texts`** manda los textos a la API en lotes de 100 (19 llamadas) y junta los vectores, el modelo usado y los tokens.
3. **`main`** convierte a una matriz NumPy y escribe los tres archivos juntos.

**Resultado:** 1,055,321 tokens reales, $0.02. El estimado de caracteres ÷ 4 daba 1,021,829, así que se quedaba ~3% corto.

---

## `retrieval/search.py`: pregunta → top-k chunks (módulo)

1. **`load_index`** lee los tres archivos. Si el número de vectores no coincide con el de chunks, falla (fail loud). Después normaliza las filas.
2. **`normalize_rows`** escala cada vector a largo 1. Así el coseno es un simple producto punto, y comparar una pregunta contra los 1,860 chunks es **una multiplicación de matriz**: `matrix @ vector`.
3. **`embed_questions`** calcula el embedding de las preguntas con **el mismo modelo** del índice.
4. **`search`** calcula las similitudes, ordena con `argsort` y devuelve los k mejores `(chunk, score)`.
5. **`source_label`** convierte un chunk a su fuente estable ("LISR 93"), con el mismo formato que el eval.

---

## `retrieval/evaluate_retrieval.py`: Recall@5 del baseline

**Entrada:** `eval_set.jsonl` (solo las 87 preguntas con respuesta) + el índice.
**Salida:** `eval/results/retrieval_baseline.json`, con la config, las métricas y el top-5 de cada pregunta.

1. Calcula el embedding de las 87 preguntas en una sola llamada.
2. Por cada pregunta: `search` (top-5) → fuentes → **`score_question`**, que da dos aciertos:
   - **any**: al menos una fuente esperada está en el top-5 (métrica principal).
   - **all**: todas las fuentes esperadas están en el top-5. Atrapa casos como gen-015, que necesita la LISR y la RMF.
3. **`summarize`** calcula las métricas global y **por origen**.
4. Imprime la tabla y los fallos.

### Resultado del baseline

| | any | all | preguntas |
|---|---|---|---|
| global | 63.2% | 54.0% | 87 |
| generadas | 70.1% | 59.7% | 67 |
| escritas a mano | **40.0%** | 35.0% | 20 |

- Las generadas salen ~30 puntos más fáciles, porque copian vocabulario del chunk. El número realista es el de las escritas a mano.
- 31 de los 32 fallos esperaban un artículo de **ley**, y el 69% del top-5 en esos fallos son reglas RMF. La RMF es el 67% del corpus y trata los mismos temas que la ley.

### Decisiones y por qué

| Decisión | Por qué |
|---|---|
| `text-embedding-3-small` | Baseline simple; `large` queda como mejora de la Fase 4. OpenAI y no local: el deploy es ligero. |
| NumPy y búsqueda exacta | Con 1,860 vectores toma milisegundos y la matemática queda a la vista. |
| Embeber solo el texto | Los headings en el embedding son un experimento de la Fase 4. |
| Recall any + all, y por origen | "any" solo es optimista con preguntas multi-fuente; el promedio global esconde la diferencia entre generadas y reales. |
| `search()` aislada | Para cambiar a híbrido o a una base vectorial solo cambia esa función. |

### Limitaciones conocidas

- El índice está en `data/processed/` (ignorado por git). Se regenera con `build_index.py` por ~$0.02.
- Con 20 preguntas escritas a mano, cada una vale 5 puntos de su Recall.

---

## `generation/generate_answers.py`: pregunta → top-5 → respuesta con citas

> **Desde la Fase 6** el prompt y las funciones de generación de esta sección viven en `generation/pipeline.py` (`answer_question`); `generate_answers.py` solo recorre el eval set. Ver "Fase 6 — Paso 1".

**Entrada:** `eval_set.jsonl` (las **102** preguntas, con y sin respuesta) + el índice.
**Salida:** `eval/results/generated_answers.jsonl`, una línea por pregunta:

```json
{"id": "hw-006", "answerable": true, "expected_sources": ["LISR 150", "RMF 3.13.7"],
 "retrieved": [{"source": "LISR 150", "score": 0.6}, "..."],
 "answer": "...", "citations": ["LISR 150", "LISR 113-F"], "abstained": false,
 "model_used": "gpt-6-luna", "input_tokens": 2900, "output_tokens": 120, "cost_usd": 0.0003,
 "retrieval_seconds": 0.4, "generation_seconds": 1.8, "latency_seconds": 2.2}
```

### Recorrido de los datos

1. **`main`** se niega a sobrescribir el archivo de salida, carga el índice (`load_index` de `search.py`) y el eval set (`load_eval_set`).
2. Por cada pregunta:
   - **Retrieval cronometrado:** un embedding por pregunta + `search` (top-5). Así la latencia es la que sentiría un usuario real.
   - **`build_messages`** arma dos mensajes: `system` con las reglas (`SYSTEM_PROMPT`) y `user` con los fragmentos y la pregunta. **`format_context`** pone cada chunk con su etiqueta entre corchetes (`[LISR 113-E]`), el mismo formato de fuente que el eval set.
   - **`generate_answer`** llama a la API en modo JSON, cronometra y revisa que vengan `answer`, `citations` y `abstained` (fail loud).
   - **`cost_usd`** calcula el costo con los tokens reales.
3. Escribe todo **al final** (todo o nada).

`generation/` importa `search.py` agregando `retrieval/` a `sys.path`, porque Python solo busca módulos en la carpeta del script que corre.

### Reglas del prompt (`SYSTEM_PROMPT`)

1. Usar solo información **explícita** en los fragmentos, no conocimiento propio.
2. Abstención **estricta**: si no está explícito → `abstained: true`, sin citas.
3. Citar solo etiquetas que aparecen entre corchetes.
4. Mencionar si un fragmento cambia o exceptúa a otro (caso gen-015: RMF 3.13.7 vs LISR 113-F).
5. Español sencillo, máximo 4 oraciones.

### Resultado (primera corrida, antes del juez)

- 102 respuestas, **$0.036**, latencia mediana **2.2 s** (máx. 7.0 s).
- **Abstención correcta:** 14/15 (falló na-010, que respondió con trampas de CFF y RMF).
- **Abstención falsa:** 27/87 (31%). En **26 de 27** el chunk correcto no estaba en el top-5, así que el "no sé" era lo correcto: el cuello de botella es el **retrieval**.
- **Citas fuera del contexto:** 0.
- 6 preguntas respondieron **sin** la fuente correcta en el top-5: sospechosas de memoria o alucinación (las revisa el juez).

### Decisiones y por qué

| Decisión | Por qué |
|---|---|
| `gpt-6-luna` | Barato y conciso para el baseline; el modelo es una variable a medir en la Fase 4. |
| Salida JSON | Las métricas (citas, abstención) se calculan con código, sin regex. |
| Abstención estricta | En lo fiscal, responder sin evidencia es peor que decir "no sé". |
| Generar y juzgar en scripts separados | Se puede re-juzgar sin pagar ni cambiar las respuestas. |
| Las 102 preguntas | Las 15 sin respuesta son las que miden la abstención. |

### Limitaciones conocidas

- Sin `temperature` ni `seed`: dos corridas pueden dar respuestas distintas. Por eso se guardan y se juzga el archivo.
- `gpt-6-luna` no tiene versión con fecha y su precio es un estimado no verificado.
- La regla 3 solo **pide** citas válidas: se verifican con código en el juez. Tampoco garantiza **fidelidad** (que la cita respalde lo afirmado).

---

## `eval/judge_answers.py`: respuestas → veredictos → métricas

**Entrada:** `generated_answers.jsonl` (no genera nada) + `data/processed/index/chunks.jsonl` (texto legal de las fuentes esperadas).
**Salida:** `eval/results/generation_baseline.json`: config (con `judge_version`), métricas y el veredicto de cada pregunta. No sobrescribe: para re-juzgar se borra o renombra a propósito.

### Quién califica qué

| Caso | Veredicto | ¿Usa LLM? |
|---|---|---|
| Con respuesta, respondió | `correcta` / `incompleta` / `incorrecta` | Sí, el juez |
| Con respuesta, dijo "no sé" | `abstencion_falsa` | No |
| Sin respuesta, dijo "no sé" | `abstencion_correcta` | No |
| Sin respuesta, respondió | `respondio_sin_respuesta` | No |

### Recorrido de los datos

1. **`load_answers`** lee las 102 respuestas; **`load_source_texts`** arma el texto completo de cada fuente (junta las partes de artículos largos) usando `source_label` de `search.py`.
2. **`grade`** aplica la tabla de arriba. Solo para las ~60 respondidas con respuesta llama a **`judge_answer`**: pregunta + referencia + respuesta del RAG + texto legal de las fuentes esperadas → JSON `{"reasoning", "label"}`. Falla si la etiqueta no es una de las 3.
3. **`summarize`** calcula las métricas para un grupo; se llama para global, generadas y escritas a mano. **`ratio`** devuelve `None` (no `0%`) si el grupo está vacío.
4. **`percentile`** da el p95 de latencia; **`retrieved_sources`** sirve para contar citas fuera de contexto y las respuestas "sin la fuente correcta".

### Las 4 versiones del juez (cómo se eligió)

Validación contra 20 etiquetas (`eval/results/judge_validation.json`):

| Versión | Idea | Coincide | Problema |
|---|---|---|---|
| v1 | Solo la referencia; `{"label", "reason"}` | 14/20 | Etiquetaba omisiones como `incorrecta`; castigaba detalles verdaderos |
| v2 | + texto legal | 13/20 | La razón decía una cosa y la etiqueta otra |
| v3 | Lista hallazgos; el código decide | 14/20 | "Omisiones" sacadas del texto legal; `["Ninguna"]` en vez de `[]` |
| **v4** | **Razona primero, luego etiqueta** | **16/20** | Marca falsos detalles verdaderos que no puede comprobar |

Por qué falla v1: el LLM escribe token por token y la etiqueta salía **antes** que la razón. v4 invierte el orden (*chain-of-thought*) y responde dos preguntas en orden: ¿afirma algo falso? → ¿omite algo de la referencia que cambie lo que hace el usuario?

### Resultado del baseline (juez v4)

| | correcta | cita correcta | abstención falsa | preguntas |
|---|---|---|---|---|
| global | **54.0%** | 88.3% | 31.0% | 87 |
| generadas | 61.2% | 90.2% | 23.9% | 67 |
| escritas a mano | **30.0%** | 77.8% | 55.0% | 20 |

- Veredictos globales: 47 correcta, 3 incompleta, 10 incorrecta, 27 abstención falsa.
- **Abstención correcta:** 93.3% (14/15). **Citas fuera de contexto:** 0.
- **Latencia:** mediana 2.21 s, p95 5.01 s. **Costo:** generación $0.036 ($0.00036 por pregunta); juez $0.11.
- Las 6 respuestas **sin la fuente correcta** en el top-5: todas `incorrecta` (memoria o alucinación).

### Decisiones y por qué

| Decisión | Por qué |
|---|---|
| Juez `gpt-5.4-mini-2026-03-17` | Distinto del generador (no se califica a sí mismo) y con fecha (no cambia sin aviso). |
| 3 etiquetas | Distinguir omisión (suele ser retrieval) de afirmación falsa (alucinación). Solo `correcta` cuenta como acierto. |
| "Cita correcta" sobre las respondidas | Cada métrica mide una cosa; las abstenciones ya tienen su métrica. Se reporta junto a la abstención falsa para que no se infle abstiéndose. |
| Juez separado del generador | Se re-juzgó 4 veces con las mismas respuestas, sin pagar generación. |
| Guardar v1–v3 | Historial del experimento y comparación gratis contra nuevas etiquetas. |

### Limitaciones conocidas

- La validación del juez usa etiquetas de **Claude**, no humanas, y v2–v4 se diseñaron mirando esos mismos 20 casos: el 80% de coincidencia es **optimista**.
  → **Resuelto en la Fase 6**: validación humana a ciegas sobre 20 casos nuevos, 19/20 (ver "Validación humana del juez v4" al final).
- El juez tiene ruido (~1 de 5 en desacuerdo). Las mejoras de la Fase 4 se comparan con el **mismo** juez v4, así que el ruido afecta a ambos lados.
- El juez de v4 es el más caro (~$0.11 por corrida) porque escribe su razonamiento.

---

## Fase 4 — Experimento 1: `retrieval/hybrid.py` (búsqueda híbrida), NO adoptado

**Idea:** embeddings (significado) + BM25 (palabras exactas), fusionados con RRF. Cada uno cubre el punto débil del otro.

**Uso:** `uv run python retrieval/evaluate_retrieval.py --method hybrid` → `eval/results/retrieval_hybrid.json`. Sin `--method` (o `--method embeddings`) corre el baseline y escribe `retrieval_baseline.json`: un archivo por método, ninguno pisa al otro.

### Recorrido de los datos

1. **`tokenize`**: minúsculas → **`strip_accents`** (NFD y quitar marcas "Mn"; también ñ → n) → regex `\w+(?:-\w+)*`, que conserva "113-e" como un solo token. Pregunta y chunks usan la misma función.
2. **`build_bm25`**: índice `BM25Okapi` (librería `rank-bm25`) sobre el texto de los 1,860 chunks, en memoria (< 1 s); la posición i corresponde a `chunks[i]`, igual que la fila i de la matriz.
3. **`bm25_search`**: un score por chunk → `argsort` → top-n.
4. **`rrf_fuse`**: cada chunk suma `1/(60 + posición)` en cada lista donde aparece; se ordena por esa suma. Usa solo posiciones, porque coseno (0–1) y BM25 (sin tope) no son comparables.
5. **`hybrid_search`**: top-20 de embeddings + top-20 de BM25 → RRF → top-5. Devuelve lo mismo que `search()` `(chunk, score)`, así que el resto del pipeline no cambia.

### Resultado

| Recall@5 any | embeddings | híbrido |
|---|---|---|
| global (87) | 63.2% | 65.5% |
| generadas (67) | 70.1% | 76.1% |
| escritas a mano (20) | 40.0% | 30.0% |

- Ganó 8 preguntas, perdió 6 (neto +2, dentro del ruido de ~1.15 puntos por pregunta).
- Sube en las **generadas** porque copian palabras del chunk, justo lo que BM25 premia. En las preguntas reales no mejora.
- **hw-014** (RESICO) se arregló: aunque "RESICO" no está en el corpus, "tasa", "mes", "pesos", "isr" coinciden con la tabla de LISR 113-E (BM25 la puso 1.ª).
- **hw-008** (funeral) se perdió: el embedding tenía LISR 151 en 2.º lugar, pero BM25 no la encontró ("funeral" ≠ "funerales", sin stemming) y RRF prefirió chunks presentes en ambas listas.

### Decisión

**No se adopta**: no hay evidencia de mejora en preguntas reales y agrega una dependencia y más código en el camino de cada pregunta. El código queda como experimento documentado; `generate_answers.py` sigue usando `search()`.

### Decisiones y por qué

| Decisión | Por qué |
|---|---|
| `rank-bm25` | Pequeña, Python puro, ~3 líneas de uso. |
| Tokenización simple (sin stemming ni stopwords) | BM25 ya da poco peso a palabras comunes; stemming es otra dependencia y otro experimento. |
| RRF con k=60 | Sin normalizar ni ajustar; 60 es el valor del paper original, no se afinó con nuestro eval. |
| Top-20 por buscador | Con top-5 por lista, un chunk 6.º en ambas nunca podría ganar por consenso. |

### Limitaciones conocidas

- No se probaron variantes (stemming, pesos) a propósito: probar muchas contra el mismo eval set hasta que una gane es **sobreajustar al eval**.

---

## Fase 4 — Experimento 2: `retrieval/rerank.py` (reranker con LLM), ADOPTADO

**Idea:** dos etapas. Los embeddings traen el **top-20** (filtro barato) y `gpt-6-luna` lee la pregunta **junto** con los 20 chunks y elige los 5 más útiles (orden preciso). Los embeddings son un *bi-encoder* (cada texto se resume solo, antes de conocer la pregunta); el reranker compara pregunta y chunk juntos.

**Techo medido antes de construirlo:** Recall@20 de embeddings = **80.5%** (a mano 65%). Un reranker solo reordena lo que llegó, así que no puede pasar de ahí. De los 32 fallos, 15 estaban entre el lugar 6 y el 20.

### Recorrido de los datos

1. **`rerank_search`** → `search()` top-20 → **`rerank`**.
2. **`format_fragments`** numera los 20: `[1] LISR 151\n<texto>`, `[2] ...`.
3. Prompt (`RERANK_PROMPT_TEMPLATE`) con el criterio de "útil": (1) contiene la respuesta, no solo el tema; (2) prefiere la regla **original** sobre las que la citan; (3) incluye lo que exceptúa o facilita otra regla. Responde JSON `{"ranking": [3, 1, 7, 12, 5]}` (*listwise*: una sola llamada).
4. **`clean_ranking`** deja solo números válidos (enteros 1–20, sin repetir). Si faltan lugares, se rellenan con el orden de los embeddings y se cuentan en `filled` (no es silencioso).
5. Devuelve `(top_chunks, info)`: los chunks con la misma forma que `search()` + ranking, tokens, costo y segundos.

### `--method` en los tres scripts (estado en la Fase 4; ver Fase 5 para los nombres actuales)

| script | `embeddings` (default) | `rerank` |
|---|---|---|
| `evaluate_retrieval.py` | `retrieval_baseline.json` | `retrieval_rerank.json` |
| `generate_answers.py` | `generated_answers.jsonl` | `generated_answers_rerank.jsonl` |
| `judge_answers.py` | `generation_baseline.json` | `generation_rerank.json` |

Cada método tiene sus archivos: el baseline nunca se pisa. En `generate_answers.py` el tiempo y el costo del reranker cuentan como parte del retrieval y del `cost_usd` de cada respuesta.

### Resultado

| | baseline | reranker |
|---|---|---|
| Recall@5 any (global / a mano) | 63.2% / 40.0% | **80.5% / 65.0%** (= techo) |
| Respuesta correcta (global / a mano) | 54.0% / 30.0% | **67.8% / 55.0%** |
| Abstención falsa | 31.0% | 11.5% |
| Incorrectas | 10 (de 60 respondidas, 16.7%) | 13 (de 77, 16.9%) |
| Abstención correcta | 93.3% | 93.3% |
| Latencia mediana / p95 | 2.2 / 5.0 s | 7.5 / 11.5 s |
| Costo por pregunta | $0.0004 | $0.0018 |

- Retrieval: ganó 15 preguntas y no perdió ninguna.
- Respuestas: 17 pasaron a `correcta`, 5 dejaron de serlo (parte es ruido: generación no determinista y juez ~80%).
- Las incorrectas suben porque responde **más**; la tasa de error por respuesta dada no cambió (~17%). Ese error es de **generación**: es el tema de la Fase 5.

### Decisiones y por qué

| Decisión | Por qué |
|---|---|
| Medir el techo primero | Si el chunk correcto casi nunca estuviera en el top-20, el reranker no podría ayudar. |
| LLM (`gpt-6-luna`) y no cross-encoder local | Sin dependencias nuevas; el deploy sigue ligero. |
| *Listwise* (una llamada) | Barato y compara los chunks entre sí. Riesgo: sesgo de posición; los candidatos van en orden de embeddings. |
| Criterio "regla original sobre las que la citan" | Ataca el patrón observado: reglas RMF que citan un artículo lo tapaban. |
| Aceptar +5 s de latencia | Pregunta fiscal: mejor correcta que rápida; se mitiga con streaming en la Fase 6. |

### Limitaciones conocidas

- Sin `temperature`: el ranking puede variar entre corridas.
- El criterio de "útil" salió de analizar fallos de este mismo eval set: hay algo de riesgo de sobreajuste.
- `gpt-6-luna` no tiene versión con fecha; su precio es un estimado no verificado.

---

## Fase 5 — Paso 1: citas por oración + fidelidad

### `generation/generate_answers.py` (prompt v2)

**Cambio:** el LLM ya no devuelve una lista de citas para toda la respuesta, sino una lista de **oraciones**, cada una con sus citas:

```json
{"sentences": [{"text": "La prima vacacional está exenta hasta 15 días de salario mínimo.", "citations": ["LISR 93"]},
               {"text": "Por el excedente pagas ISR.", "citations": ["LISR 93"]}],
 "abstained": false}
```

- Regla 2 del prompt: toda oración con un dato (cifra, plazo, tasa, condición o regla) lleva al menos una cita; solo un conector ("Hay dos casos:") puede ir sin citas.
- **`check_sentences`** falla si la forma no es la esperada (fail loud).
- Para que el juez de corrección y la métrica "cita correcta" sigan igual, se guardan también `answer` (las oraciones unidas) y `citations` (**`all_citations`**: todas las citas, sin repetir).
- **Nombres con versión:** `answers_<método>_<PROMPT_VERSION>.jsonl` (por ejemplo `answers_rerank_v2.jsonl`). Los archivos del prompt v1 conservan sus nombres originales (`generated_answers.jsonl`, `generated_answers_rerank.jsonl`).

### `eval/judge_answers.py`

Ya no usa `--method`: recibe **`--answers <archivo>`** y escribe `graded_<nombre del archivo>.json`. Así califica cualquier método o versión de prompt sin agregar opciones. Las primeras calificaciones conservan sus nombres (`generation_baseline.json`, `generation_rerank.json`).

### `eval/judge_faithfulness.py` (nuevo)

**Fidelidad ≠ corrección:** corrección compara contra la **referencia**; fidelidad revisa que cada oración esté respaldada por los chunks que el LLM **vio y citó**. Una oración verdadera que no está en sus chunks citados salió de la memoria del LLM: el usuario no puede verificarla.

1. **`load_chunk_texts`**: `chunk_id` → texto, para reconstruir exactamente lo que vio el generador.
2. Por cada respuesta **no abstenida**: **`format_sentences`** (oraciones numeradas con sus citas) + **`cited_fragments`** (texto de los chunks **recuperados** que la respuesta cita).
3. **`judge_record`**: una llamada a `gpt-5.4-mini` por respuesta; por oración devuelve razonamiento **y después** veredicto: `respaldada`, `no_respaldada` o `sin_dato` (conector, no cuenta). **`check_verdicts`** exige un veredicto válido por oración y en orden.
4. Métricas: % de oraciones respaldadas y % de respuestas 100% fieles. **Diagnóstico:** si existe `graded_<archivo>.json`, cuenta las `incorrecta` que son 100% fieles.

### Resultado (reranker, prompt v1 → v2)

| | v1 | v2 |
|---|---|---|
| Respuesta correcta (global / a mano) | 67.8% / 55.0% | 71.3% / 45.0% |
| Incorrectas | 13 | 10 |
| Abstención correcta / falsa | 93.3% / 11.5% | 93.3% / 12.6% |
| Latencia mediana | 7.5 s | 7.4 s |

- Diferencias dentro del ruido (+3 / −2 preguntas): las citas por oración **no empeoran** la corrección y hacen verificable cada frase.
- **Fidelidad:** 90.6% de oraciones respaldadas (149), **83.1%** de respuestas 100% fieles. El juez de fidelidad también es estricto: varias razones dicen "el fragmento sí dice X, pero…" y marca `no_respaldada` por matices de redacción.
- **Diagnóstico:** 6 de las 10 `incorrecta` son 100% fieles. 4 (gen-015, gen-070, hw-013, hw-017) probablemente son errores del juez de corrección. 2 (gen-023, hw-005) son fieles a un chunk que **no aplica al caso** (no tenían la fuente correcta): fidelidad no mide **pertinencia**.

### Decisiones y por qué

| Decisión | Por qué |
|---|---|
| Citas por oración | La fidelidad se revisa frase por frase y la UI podrá mostrar la fuente junto a cada frase. |
| Lista de oraciones en JSON | Sin regex; cada oración trae sus citas explícitas. |
| Una llamada de fidelidad por respuesta | Barato (~$0.14); riesgo de revisar con menos cuidado respuestas largas. |
| El juez v4 de corrección no cambia | Para seguir comparando contra el baseline. |

### Limitaciones conocidas

- El juez de fidelidad no fue validado contra etiquetas humanas.
- Fidelidad no detecta reglas que no aplican al caso (pertinencia).

---

## Fase 5 — Paso 2: regla de pertinencia (prompt v3), ADOPTADO

**Problema:** respuestas **fieles pero incorrectas**: citan bien un fragmento que habla del mismo tema pero de **otra situación** (hw-005: pensión del IMSS respondida con LISR 155). La fidelidad no lo detecta porque no mide **pertinencia**.

**Cambio en `SYSTEM_PROMPT` (regla 3 nueva):** antes de usar un fragmento, verificar que aplica a la situación de la persona (régimen o tipo de ingreso, residencia); un fragmento del mismo tema pero de otra situación no responde. La regla de abstención (4) pasa a decir "si ningún fragmento **aplicable** contiene la respuesta".

**Criterio de adopción fijado ANTES de correr** (anotado en el código junto a `PROMPT_VERSION`): incorrectas 10 → **≤ 7** y abstención falsa 11 → **≤ 15**.

### Resultado (reranker, v2 → v3)

| | v2 | v3 | criterio |
|---|---|---|---|
| Incorrectas | 10 | **7** | ≤ 7 ✅ |
| Abstención falsa | 11 | **11** | ≤ 15 ✅ |
| Respuesta correcta (global / a mano) | 71.3% / 45.0% | **73.6% / 60.0%** | |
| Abstención correcta | 93.3% | 93.3% | |
| Oraciones respaldadas / respuestas 100% fieles | 90.6% / 83.1% | 88.3% / 83.1% | |
| Latencia mediana | 7.4 s | 7.8 s | |

- **hw-005** ahora se abstiene en vez de citar una regla que no aplica.
- **Evidencia débil:** las incorrectas bajaron justo al límite y **15 preguntas cambiaron de veredicto en ambas direcciones** entre corridas (generador, reranker y juez no deterministas). Se adopta porque cumplió el criterio fijado de antemano; mover la meta después sería trampa.
- Las 7 `incorrecta` son 100% fieles según el juez de fidelidad: o el juez de corrección castiga detalles verdaderos, o son reglas que no aplican y la v3 no detectó.

### Limitaciones conocidas

- Una sola corrida por configuración. Para comparar diferencias chicas habría que repetir (~3 veces) y reportar promedio y rango, o fijar `temperature=0` si el modelo lo permite.

---

## Fase 6 — Paso 1: la API (`generation/pipeline.py` + `api/app.py`)

### Refactor: `generation/pipeline.py` es el centro

Antes, los pasos "buscar → rerank → generar" vivían dentro del `main()` de `generate_answers.py`, mezclados con leer el eval set y escribir archivos. Ahora:

| Archivo | Qué tiene | Quién lo usa |
|---|---|---|
| `generation/pipeline.py` | `SYSTEM_PROMPT` (v3), `MODEL`, `K`, precios, `format_context`, `build_messages`, `check_sentences`, `all_citations`, `generate_answer`, `cost_usd` y **`answer_question`** | el eval y la API |
| `generation/generate_answers.py` | solo `load_eval_set` y `main()`: recorre el eval set, llama a `answer_question` y guarda cada registro | se corre a mano para medir |
| `api/app.py` | contrato Pydantic, `lifespan`, `cited_sources` y `POST /ask` | `uvicorn` |

**Por qué:** el eval debe medir **exactamente** el código que se despliega. Con una sola función, cambiar el prompt cambia el eval y la API a la vez; con dos copias, el 73.6% podría ser de un sistema que ningún usuario ve.

**`answer_question(question, client, matrix, chunks, index_info, method="rerank")`:**
1. `embed_questions` (search.py) → vector de la pregunta.
2. `rerank_search` (rerank.py): embeddings top-20 → gpt-6-luna elige 5. Con `method="embeddings"`, `search()` top-5 (baseline Fase 3, solo para el eval).
3. `generate_answer` → JSON `{"sentences": [...], "abstained"}`, validado con `check_sentences`.
4. Devuelve lo de `generate_answer` + `top_chunks`, `rerank_cost_usd`, `cost_usd`, `retrieval_seconds`, `latency_seconds`.

`answer_question` **no** carga el índice ni crea el cliente: los recibe. Quien la llama los crea **una vez** (la API al arrancar, el eval antes de su loop).

Los archivos `answers_*.jsonl` tienen exactamente los mismos campos que antes del refactor.

### Recorrido de una petición en `api/app.py`

```
Arranque (lifespan, una sola vez):
  load_dotenv() → load_index() → resources = {matrix, chunks, index_info, client=OpenAI()}

POST /ask {"question": "..."}
  1. AskRequest (Pydantic): quita espacios de los extremos, exige 1–1000 caracteres
        └─ si falla → 422 automático (la función ask() ni siquiera corre)
  2. ask(): answer_question(question, resources[...])  → ~8–15 s (3 llamadas a OpenAI)
  3. cited_sources(citations, top_chunks): por cada etiqueta citada, junta el texto
     de los chunks del top-5 con esa etiqueta (un artículo largo puede venir en partes);
     si la etiqueta no está en el top-5 → text = None (visible, no se esconde)
  4. AskResponse (Pydantic) valida la salida → JSON
```

**Contrato:**

```
Entrada:  {"question": "Me dieron 15 días de aguinaldo, ¿cuánto de eso está libre de impuestos?"}
Salida:   {"sentences": [{"text": "...", "citations": ["LISR 93"]}],
           "abstained": false,
           "sources": [{"label": "LISR 93", "text": "Artículo 93. No se pagará..."}],
           "latency_seconds": 15.16}
```

`GET /docs` (documentación interactiva) lo genera FastAPI a partir de los modelos Pydantic.

Uso (desde la raíz, porque las rutas del índice son relativas a ella):
```
uv run uvicorn api.app:app --port 8000
```

### Prueba manual

| Petición | Resultado |
|---|---|
| hw-001 (aguinaldo) | 200, cita LISR 93 con su texto, 15.2 s |
| hw-014 (RESICO) | 200, se abstiene (igual que en el eval v3: LISR 113-E no llega al top-5), 11.1 s |
| `""`, `"   "`, 1001 caracteres, body sin `question` | 422 los cuatro |

### Decisiones y por qué

- **FastAPI** (no Flask): valida entrada/salida con Pydantic y genera `/docs` solo.
- **Índice y cliente en `lifespan`:** se crean una vez; el cliente reutiliza conexiones HTTP con OpenAI (cada pregunta hace 3 llamadas).
- **`def ask` y no `async def`:** el cliente de OpenAI es síncrono; dentro de `async def` bloquearía el event loop y congelaría a todos los usuarios. Con `def`, FastAPI usa un pool de hilos.
- **Máximo 1000 caracteres:** la pregunta más larga del eval tiene 345; el límite acota el costo por petición y el espacio para *prompt injection*.
- **`sources` con el texto legal:** la UI puede mostrar el artículo junto a la respuesta para que el usuario verifique.

### Limitaciones conocidas

- ~~Sin **rate limiting**~~ → resuelto con un tope diario global (ver "Fase 6 — Paso 4").
- Latencia: 11–15 s en las 2 pruebas, contra 7.8 s de mediana en el eval. Con 2 muestras no es concluyente; el *streaming* se decide con la UI.
- Si OpenAI falla o el LLM devuelve un JSON con otra forma, la API responde 500 sin mensaje claro.
- Tras el refactor no se volvió a correr el eval completo (~13 min, ~$0.18); se verificó que los imports funcionan y la API ejercita `answer_question` de punta a punta.

---

## Fase 6 — Paso 2: la UI (`api/static/index.html` + `api/static/app.js`)

Una página HTML + JavaScript simple, servida por la **misma** FastAPI: un solo servicio, un solo contenedor, un solo deploy. La página usa `POST /ask` igual que cualquier cliente externo.

| Archivo | Qué tiene |
|---|---|
| `api/static/index.html` | estructura y estilo: caja de texto (`maxlength=1000`), botón, línea de estado, zona de respuesta, sección "Fuentes citadas" (oculta al inicio) y aviso "no es asesoría fiscal" |
| `api/static/app.js` | la lógica, en 6 funciones (abajo) |
| `api/app.py` | `GET /` → `index.html` (`FileResponse`); `app.mount("/static", StaticFiles(...))` sirve `app.js` |

### Recorrido en `app.js`

```
El usuario envía el formulario
  └─> handleSubmit(event)
        1. event.preventDefault()        (sin esto el navegador recarga la página)
        2. clearResults()                (borra la respuesta anterior)
        3. estado "Buscando en la ley… (~10 s)" y botón deshabilitado
              (un segundo clic mandaría una segunda petición pagada)
        4. askQuestion(texto) ── fetch POST /ask ──> {ok, status, body}
              body = JSON, o null si la respuesta no era JSON (un 500 en texto plano)
        5a. ok    → renderAnswer(body)    un <p> por oración + una etiqueta por cita
                    renderSources(body.sources)  un <details> desplegable por fuente
        5b. error → errorMessage(status)  422 → "vacía o muy larga"; otro → "error del servidor"
        5c. fetch falló (servidor apagado) → "No se pudo conectar con el servidor"
        6. finally: el botón se vuelve a habilitar (en éxito o en error)
```

- **Abstención:** `renderAnswer` le pone la clase `abstained` (fondo amarillo), para que "no lo encontré" no se confunda con una respuesta.
- **Fuente con `text: null`** (cita que no estaba en el top-5): se muestra "Esta cita no estaba entre los fragmentos que leyó el modelo", en vez de esconderla.

### Decisiones y por qué

- **HTML + JS servido por FastAPI** (no Streamlit): Streamlit sería un segundo servicio que desplegar.
- **`textContent`, nunca `innerHTML`:** todo texto del usuario o del LLM se inserta como texto. Con `innerHTML`, un `<script>` que el LLM escribiera por *prompt injection* se ejecutaría en la página (**XSS**).
- **Sin streaming por ahora:** la respuesta es JSON (oraciones + citas + `abstained`), que no se puede leer a medias, y el rerank (~3–4 s) no tiene nada que mostrar. Streamear de verdad pediría cambiar el formato del prompt y volver a medir el eval. Por ahora, un mensaje de espera.
- **`maxlength=1000` en el HTML** es solo comodidad; quien valida es la API (cualquiera puede llamar a `/ask` sin la página).

### Prueba

- `GET /` → 200 HTML; `GET /static/app.js` → 200 JS; archivo inexistente → 404.
- Sintaxis de `app.js` verificada con un parser (esprima); los 7 `id` que usa el JS existen en el HTML.
- Prueba manual en el navegador (usuario): pregunta respondida, abstención y pregunta vacía funcionan.

### Limitaciones conocidas

- Espera de 8–15 s con solo un mensaje fijo (streaming o eventos de progreso, más adelante si hace falta).
- Un 500 muestra un mensaje genérico; el detalle solo queda en la terminal del servidor.

---

## Fase 6 — Paso 3: Docker (`Dockerfile` + `.dockerignore`)

Una **imagen** empaqueta Python 3.12, las dependencias exactas de `uv.lock`, el código y el índice; un **contenedor** es esa imagen corriendo. El servidor de deploy corre la misma caja que se probó en local.

Uso (desde la raíz; `data/processed/index/` debe existir):
```
docker build -t rag-sat .
docker run --rm --env-file .env -p 8000:8000 rag-sat
```

### Qué entra a la imagen y qué no

| Entra | No entra (`.dockerignore` o simplemente no se copia) |
|---|---|
| `pyproject.toml`, `uv.lock`, `.python-version` | `.env` (**la key**), `.venv/`, `__pycache__/`, `.git/` |
| `retrieval/`, `generation/`, `api/` | `data/*.pdf`, `ingestion/`, `eval/`, `*.md` |
| `data/processed/index/` (el índice que midió el eval) | |

El Dockerfile copia carpeta por carpeta (no `COPY . .`); `.dockerignore` es una **segunda red**: aunque un `COPY` futuro fuera más amplio, `.env` no puede entrar.

### Orden de las capas (por qué así)

```
FROM python:3.12-slim                       base: Debian + Python 3.12
COPY --from=ghcr.io/astral-sh/uv:0.14.0     uv, misma versión que en local
ENV UV_PYTHON_DOWNLOADS=never               usar el Python de la base, no descargar otro
WORKDIR /app                                rutas relativas igual que en la raíz del proyecto
COPY pyproject.toml uv.lock .python-version ┐ cambian poco → quedan en caché
RUN uv sync --frozen --no-install-project   ┘ (instalar dependencias: ~19 s)
COPY retrieval/ generation/ api/            ┐ cambian seguido → solo se rehace esto
COPY data/processed/index/                  ┘
ENV PATH=/app/.venv/bin:$PATH               "uvicorn" = el del .venv de uv
CMD sh -c "exec uvicorn api.app:app --host 0.0.0.0 --port ${PORT:-8000}"
```

- **Caché de capas:** Docker reutiliza cada paso que no cambió; en el primero que cambió, rehace ese y todos los de abajo. Cambiar `app.py` solo rehace los últimos `COPY` (segundos); `uv add` rehace desde `COPY pyproject.toml uv.lock`.
- **`--frozen`:** instala exactamente lo que dice `uv.lock`; falla si el lock no corresponde a `pyproject.toml`.
- **`--host 0.0.0.0`:** escucha en todas las interfaces del contenedor. Con el default `127.0.0.1` solo lo alcanzarían programas **dentro** del contenedor, y `-p 8000:8000` no serviría.
- **`--port ${PORT:-8000}`:** Render indica el puerto con la variable `PORT` (default 10000) y manda ahí el tráfico; en local no existe y se usa 8000. El `CMD` en formato JSON no expande variables, por eso pasa por `sh -c`; el `exec` reemplaza al shell por uvicorn, que queda como proceso 1 y recibe la señal de apagado (SIGTERM). Probado: sin `PORT` → 8000; con `PORT=10000` → 10000; `docker stop` tarda 1 s (cierre limpio).

### La key: en tiempo de ejecución, nunca en la imagen

- Una imagen son capas que cualquiera con la imagen puede extraer; una key copiada (aunque se borre después) queda en su capa.
- Entra con `docker run --env-file .env` (en el deploy, con los "secrets" de la plataforma). `load_dotenv()` en `lifespan` no encuentra `.env` dentro del contenedor y no hace nada; la variable ya viene del entorno.
- **Bug encontrado:** `.env` tenía `OPENAI_API_KEY="sk-..."`. `python-dotenv` quita las comillas, pero `docker --env-file` las deja como parte del valor → **401** de OpenAI. Arreglo: `.env` sin comillas (documentado en el Dockerfile).

### Prueba (contenedor en el puerto 8001)

- Imagen: 680 MB; dentro de `/app` no hay `.env` ni variable `OPENAI_API_KEY`.
- `GET /` y `/static/app.js` → 200; `POST /ask` (aguinaldo) → 200 con LISR 93 y su texto; vacía / espacios / 1001 caracteres / sin campo → 422.
- Con `--env-file .env` ya sin comillas → 200.
- La misma pregunta del aguinaldo se respondió en 3 corridas y se abstuvo en 1: el pipeline no es determinista (mismo ruido medido en la Fase 5).

### Limitaciones conocidas

- **680 MB:** incluye dependencias que la API no usa (`pymupdf` para la ingesta, `rank-bm25` del experimento híbrido). Se podrían separar en grupos de dependencias de `uv`.
- **Corre como root** dentro del contenedor; lo recomendable en producción es un usuario sin privilegios.
- ~~El índice no está en git~~ → resuelto: `data/processed/index/` se versiona en git (ver nota bajo la vista general).

---

## Fase 6 — Paso 4: tope diario global (protección del presupuesto)

Con una URL pública, cualquiera puede gastar el presupuesto de OpenAI (~$0.0018 por pregunta). Dos capas:

1. **Límite de gasto en el panel de OpenAI** (fuera del código): la red de seguridad dura; OpenAI rechaza llamadas al llegar al tope.
2. **Tope diario global en `api/app.py`**: máximo `DAILY_QUESTION_LIMIT` preguntas pagadas al día **entre todos los usuarios** (default 300 ≈ $0.54/día como máximo). Al pasarlo, `POST /ask` responde **429** hasta el día siguiente (medianoche UTC).

### Recorrido

```
POST /ask
  1. Pydantic valida → si falla, 422 (no gasta cupo: ask() ni corre). Un body ilegible → 400 (tampoco).
  2. ask() → take_daily_slot():
        with question_counter_lock:              (un hilo a la vez)
            ¿cambió el día (UTC)? → day = hoy, count = 0
            count >= DAILY_QUESTION_LIMIT? → False → HTTPException 429
            count += 1 → True
  3. answer_question(...)  (el cupo se toma ANTES: una pregunta que falla a medias ya gastó)
```

- `question_counter = {"day": "2026-12-26", "count": 41}` vive en memoria.
- `DAILY_QUESTION_LIMIT` se lee de una variable de entorno (default 300): se cambia en la plataforma de deploy sin tocar código, y con `0` o `1` se prueba el 429 sin gastar.
- `app.js`: `errorMessage(429)` muestra "Se alcanzó el límite diario de preguntas de esta demo. Intenta mañana."

### Decisiones y por qué

- **Global y no por IP:** protege el dinero aunque el abuso venga de muchas IPs; por IP, detrás de Render la IP real llega en `X-Forwarded-For`, que se puede falsificar. Costo: un abusador puede agotar el tope y dejar la demo sin servicio ese día (el dinero queda a salvo).
- **Lock (`threading.Lock`):** FastAPI corre los `def` en varios hilos a la vez; sin el candado, dos peticiones podrían leer `count=299` y pasar las dos (*race condition*).
- **En memoria, no en una base de datos:** un reinicio pone el contador en cero, pero en Render gratis el reinicio pide 15 min sin tráfico: durante un abuso el servicio sigue despierto y el tope frena. Lo que se escape lo cubre el límite de OpenAI (defensa en capas). Una base de datos o Redis sería otro servicio que desplegar.

### Prueba

- 50 hilos simultáneos con límite 10 → exactamente **10** concedidos, 40 rechazados; al cambiar el día, el contador vuelve a 0.
- Servidor con `DAILY_QUESTION_LIMIT=1`: pregunta vacía → 422 (sin gastar), primera pregunta → 200, segunda → **429** con el mensaje.

### Limitaciones conocidas

- Se reinicia con cada arranque del servidor (ver arriba) y supone **una sola instancia**: con varias, cada una tendría su propio contador.
- El día cambia a medianoche **UTC** (18:00 en el centro de México), no a medianoche local.

---

## Validación humana del juez v4 (`eval/validate_judge_human.py`)

**Problema:** todas las cifras de "respuesta correcta" (73.6% del sistema actual) vienen del juez LLM v4. La primera validación (`judge_validation.json`) usó etiquetas de **Claude** sobre los **mismos 20 casos** con los que se diseñó v4: su 16/20 era optimista.

**Método** (para que la prueba valga):
- **Casos nuevos:** se excluyen los 20 ids de `judge_validation.json`.
- **Al azar con semilla** (`SEED = 42`): 20 de las 76 respuestas que el juez calificó en `graded_answers_rerank_v3.json` (las abstenciones se deciden en código, no necesitan validación).
- **A ciegas:** el CSV no trae la etiqueta del juez (evita el sesgo de anclaje).
- **Humano:** etiquetadas por el dueño del proyecto con las mismas definiciones que usa el juez.

### Recorrido

```
export:  graded_answers_rerank_v3.json ─┐
         judge_validation.json (excluir)┴─> pick_sample() ─> eval/review/human_labels.csv
                                             (20 casos, human_label vacío; ignorado por git)
             ↓ etiquetado a mano
compare: human_labels.csv ─> read_human_labels() (falla si falta o sobra una etiqueta)
         + veredictos del juez ─> confusion_table() ─> eval/results/judge_validation_human.json
```

`judge_validation_human.json` guarda las 20 etiquetas humanas, los veredictos y razonamientos del juez, la tabla de confusión y los desacuerdos: la validación se puede auditar sin el CSV.

### Resultado

| | |
|---|---|
| Coincidencia | **19/20** |
| "correcta" del juez confirmada por el humano | **19/19** |
| Desacuerdos | 1: gen-070, juez `incompleta`, humano `correcta` |

- **gen-070** (plan personal de retiro): la respuesta dice que las aportaciones y los intereses se "actualizan", pero omite **el periodo** (desde diciembre del año en que se hicieron hasta el mes anterior a recibir el dinero), que es justo el "cómo" de la pregunta. El juez fue **más estricto** que el humano; la etiqueta humana no se cambió después de ver al juez (rompería la validación a ciegas).
- **Conclusión:** en esta muestra el 73.6% **no está inflado** por "correctas" falsas.

### Limitaciones conocidas

- **19/19 no es 100%:** con 0 errores en 19 casos, la "regla del 3" da una precisión real de "correcta" probablemente ≥ ~84%.
- La muestra al azar no trajo ninguna `incorrecta` (refleja 64 correctas de 76): valida la etiqueta "correcta", no la **detección de errores**.
- Un solo etiquetador, no experto en impuestos; compara contra la referencia, que la escribió/revisó el mismo proyecto.

---

## Fase 6 — Paso 5: deploy en Render

Demo pública: **https://rag-sat.onrender.com** (UI en `/`, documentación de la API en `/docs`).

### Cómo está configurado

| Qué | Valor | Por qué |
|---|---|---|
| Código | repo público `JosueVP17/rag-sat`, rama `main` | Render lee el repo; cada `git push` a `main` vuelve a construir y desplegar solo |
| Runtime | Docker (el mismo `Dockerfile` probado en local) | la caja que corre en Render es la misma que se probó |
| Plan | Free: 512 MB RAM, 0.1 CPU, 750 h/mes | gratis; la app usa poca CPU (el tiempo se va en las llamadas a OpenAI) |
| Puerto | Render define `PORT` (10000); el `CMD` usa `${PORT:-8000}` | ver Paso 3 |
| Secrets | `OPENAI_API_KEY` (sin comillas) como variable de entorno de Render | la key nunca está en git ni en la imagen |
| Tope diario | `DAILY_QUESTION_LIMIT` (default 300 si no se define) | primera capa de protección del presupuesto (Paso 4) |
| Límite de gasto | en el panel de OpenAI | red de seguridad dura |

### Antes del deploy (pasos que lo hicieron posible)

1. **Índice en git** (`data/processed/index/`, ~16.5 MB): Render construye desde el repo, así que el índice tenía que estar ahí (y es el mismo que midió el eval).
2. **Repo en GitHub**: historial reescrito con `git filter-repo` antes del primer push, para (a) cambiar el email personal por el `noreply` de GitHub en todos los commits y (b) sacar `CLAUDE.md` y `APRENDIZAJES.md` (archivos personales, ahora en `.gitignore`). Los hashes de commit cambiaron; 4 commits que solo tocaban `APRENDIZAJES.md` quedaron vacíos y se eliminaron.
3. **`PORT`** en el `CMD` y **tope diario** en la API.

### Prueba del servicio desplegado

| Petición | Resultado |
|---|---|
| `GET /` | 200, 0.3 s |
| `GET /static/app.js`, `GET /docs` | 200 |
| `POST /ask` vacía | 422 |
| `POST /ask` (aguinaldo) | 200 en 14.7 s (14.5 s en el servidor), cita LISR 93 con su texto |

La latencia es parecida a la local (11–15 s en pruebas sueltas; mediana del eval 7.8 s): la CPU chica del plan gratis no la empeora, porque casi todo el tiempo son las 3 llamadas a OpenAI.

### Limitaciones conocidas

- **Arranque en frío:** el plan gratis duerme el servicio tras 15 min sin tráfico; la primera visita después tarda ~1 min (según Render; no se midió, el servicio estaba despierto en la prueba).
- **Una sola instancia y contador en memoria:** el tope diario se reinicia cuando el servicio se duerme (cubierto por el límite de gasto de OpenAI).
- **Sin monitoreo:** los errores solo se ven en los logs de Render; no hay alertas ni métricas de uso.
- Imagen de 680 MB con dependencias que la API no usa (`pymupdf`, `rank-bm25`): builds más lentos.
