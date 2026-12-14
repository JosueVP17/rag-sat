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
```

(`processed/` = `data/processed/`, ignorado por git porque se regenera.)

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
