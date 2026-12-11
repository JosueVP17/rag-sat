# Flujo de datos

Cómo viajan los datos por el proyecto. Se actualiza en cada commit.

---

## Vista general (estado actual)

```
data/CFF.pdf ─────────┐                         ┌─> data/processed/CFF.jsonl ──┐
                      ├──> ingestion/extract.py ┤                              ├──> ingestion/chunk.py ──> data/processed/chunks.jsonl
data/Ley del ISR.pdf ─┘                         └─> data/processed/LISR.jsonl ─┘

data/Resolución Miscelánea Fiscal 2026.pdf  (todavía sin procesar: formato distinto)
```

Orden de ejecución: `extract.py` y luego `chunk.py`. El segundo lee lo que escribe el primero.

---

## `ingestion/extract.py`: PDF → texto limpio por página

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

## `ingestion/chunk.py`: texto limpio → chunks por artículo

**Entrada:** `data/processed/CFF.jsonl` y `LISR.jsonl` (una página por línea).
**Salida:** `data/processed/chunks.jsonl`, con un chunk por línea:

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
