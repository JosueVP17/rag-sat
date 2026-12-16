# Revisión de `questions_review.csv` (80 preguntas)

Sugerencias, no decisiones. Tú llenas `decision` en el CSV.
Verifiqué ~35 filas palabra por palabra contra `chunk_text`; el resto contra lo que sé de la ley.

## Resumen

| Sugerencia | Filas |
|---|---|
| Descartar | 13 |
| Corregir | 10 |
| Aceptar | 57 (4 con `extra_sources`) |

## Descartar

| id | Motivo |
|---|---|
| gen-012 | Trivial ("¿pago ISR por honorarios?"). Casi cualquier chunk la responde, no mide nada. |
| gen-018 | Duplica gen-015 (mes de la anual en RESICO). |
| gen-022 | Empresa extranjera de servicios digitales. No es persona física. |
| gen-053 | Duplica gen-040 (préstamos/premios > $600,000). Pon `RMF 3.11.1` como extra en gen-040. |
| gen-054 | Cómo calcula el patrón la retención (Reglamento, Anexo 8). Pregunta de nómina, no de contribuyente. |
| gen-055 | Asimilados con más de 75 millones al año. Nadie común. |
| gen-057 | Art. 209 es RESICO de **personas morales**. Fuera de alcance. |
| gen-059 | "Aplicar las reglas previstas para esa combinación" no se entiende sin leer el chunk. |
| gen-062 | Obligación de la fiduciaria, no del contribuyente. |
| gen-065 | Residente en el extranjero. Fuera de alcance. |
| gen-076 | Persona moral. |
| gen-079 | Obligación del asesor fiscal. |
| gen-080 | Obligación del contador que dictamina. |

## Corregir

| id | Problema | Corrección sugerida |
|---|---|---|
| gen-015 | **Respuesta engañosa.** RMF 3.13.7 releva de presentar la anual por ingresos de RESICO (el pago mensual es definitivo). La ley dice abril, la RMF lo quita. | Answer: "La ley (113-F) pide presentarla en abril, pero la RMF 3.13.7 te releva de ella por los ingresos de RESICO." `extra_sources`: `RMF 3.13.7; LISR 113-G` |
| gen-016 | La pregunta no dice RESICO. Fuera de RESICO la retención es 10% (LISR 106 / 116), no 1.25%. | Question: "Estoy en RESICO y trabajo por mi cuenta o rento un bien a una empresa…" |
| gen-023 | "Quien me paga" es ambiguo. El 20% sin RFC aplica solo a plataformas digitales. | Question: "Si vendo por una plataforma digital y no le doy mi RFC…" |
| gen-030 | "Con algunas excepciones" esconde lo importante: la pérdida **no** se resta de sueldos ni de actividad empresarial/profesional. | Answer: nombrar esas dos excepciones. |
| gen-039 | Herencia exenta, sí, pero si tus ingresos totales del año pasan de $500,000 debes declararla (LISR 150). | Agregar esa condición. `extra_sources`: `LISR 150` |
| gen-050 | "Un pago provisional" no dice cuánto. Para regalías la persona moral retiene con la **tasa máxima** de la tarifa del art. 152, sin deducciones. | Answer: incluir la tasa y que te da comprobante. |
| gen-061 | Omite condición: aplica a quien cumple el art. 116, tercer párrafo (renta mensual ≤ 10 salarios mínimos). | Agregar condición. `extra_sources`: `LISR 116` |
| gen-007 | Omite que parte de la indemnización está exenta (90 UMA por año de servicio). Una persona real querría saberlo primero. | Agregar la exención. `extra_sources`: `LISR 93` |
| gen-020 | "Conforme a otras reglas" es vago. | Answer: "pasarías al régimen de actividad empresarial (Título IV, Cap. II, Sec. I) o al de arrendamiento (Cap. III)". |
| gen-044 | Omite que necesitas CFDI del psicólogo. | Agregar requisito de factura. |

## Aceptar con `extra_sources`

| id | Agregar |
|---|---|
| gen-028 | `RMF 3.14.2` |
| gen-040 | `RMF 3.11.1` |
| gen-058 | `LISR 113-F` (es la regla que la RMF releva) |
| gen-069 | `LISR 135; LISR 136` |

## A tu criterio (pregunta 1: ¿la haría alguien común?)

Correctas, pero técnicas: gen-009, gen-026, gen-041, gen-052, gen-071, gen-072, gen-073.

## Problemas del set completo (no de filas)

1. **Faltan las preguntas más comunes.** El generador hizo una pregunta por chunk, así que el set imita al corpus, no a los usuarios. No hay: aguinaldo, PTU, prima vacacional exentos (LISR 93); exención por venta de casa habitación (93 XIX); deducciones personales comunes y su tope global (151); plazo de la anual (150); tabla de tasas RESICO (113-E); multas por no declarar (CFF 81/82); inscripción al RFC (CFF 27).
2. **Cero preguntas sin respuesta.** La meta es ~15. Sin ellas no puedes medir abstención.
3. **Si descartas las 13**, quedan 67. Faltan ~33 para llegar a ~100.
