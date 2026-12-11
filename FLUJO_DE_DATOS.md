# Flujo de datos

Cómo viajan los datos por el proyecto. Se actualiza en cada commit.

---

## Vista general (estado actual)

```
data/CFF.pdf ─────────┐
                      ├──> ingestion/extract.py ──> data/processed/CFF.jsonl
data/Ley del ISR.pdf ─┘                         └─> data/processed/LISR.jsonl

data/Resolución Miscelánea Fiscal 2026.pdf  (todavía sin procesar: formato distinto)
```

Siguiente paso de la Fase 1: leer los `.jsonl` y partirlos en chunks por artículo.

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
