# Registro de Decisiones Técnicas (Architecture & DS Decision Log)

Este documento registra las decisiones tomadas durante el desarrollo, qué se buscó validar en cada etapa y qué hallazgos empíricos guiaron los cambios.

## Tramo 1: Construcción y Auditoría del Dataset
1. **Fuente base (`kagglehub`):** El portal de NYT Developer cerró nuevas registraciones de API keys. Se adoptó descarga automática vía `kagglehub` (`goodreads_2024` y `nyt_fiction` 1931–2020) manteniendo soporte opcional para NYT API.
2. **Cobertura de páginas y recepción (`Open Library` + `Google Books`):**
   - Open Library por ISBN + fallback a mediana de obra (`search.json`) alcanzó `82.0%–100%` de cobertura de páginas.
   - Google Books API sin clave devolvió `0%` por límites de cuota (`429`) y ausencia de `textSnippet` útil en títulos recientes; se mantuvo opcional (`--skip-google-books`) y se descartó depender de POV en Tramo 1 por falta de señal empírica.
3. **Género del autor (`Wikidata` + `gender-guesser`):**
   - Wikidata solo resolvió `9%–18%` de autores contemporáneos. Se priorizó filtro por ocupación literaria (`P106`) y se sumó `gender-guesser` como respaldo explícito, llevando la cobertura a `92.4%–94.0%` con trazabilidad en `author_gender_source` (`wikidata` vs. `name_heuristic` vs. `unknown`).
4. **Control de *Data Leakage* en hashtags:**
   - La auditoría de `top_themes_summary.csv` reveló `#new_york_times_bestseller` (120 libros) y `#new_york_times_reviewed` (16 libros) como etiquetas *post-hoc* de Open Library. Se bloquearon explícitamente en `src/features/tags.py`.
5. **Muestreo estratificado por año (`--sample-per-year`):**
   - `nyt_fiction` está ordenado cronológicamente; tomar `--max-books 200` concentraba casi todo en 2010. Con `--sample-per-year 30` se obtuvo una serie balanceada 2010–2020 (327 libros únicos; mediana estable entre 384 y 426 páginas, pico en 2015 de 464).

## Tramo 2: Modelo Predictivo (Bestseller vs. Ficción Adulta Comparable)
1. **Split temporal estricto (`< 2018` vs `>= 2018`):** Entrenamiento con 2010–2017 (`480` filas) y evaluación sobre años futuros 2018–2020 (`180` filas).
2. **Corrección de sesgo de población:**
   - La primera corrida alcanzó `ROC-AUC ~0.84`, pero la auditoría de `top_feature_signals.csv` reveló que el muestreador negativo (`subject:fiction`) incluía libros infantiles y juveniles (`#juvenile_fiction` `-2.90`, `#childrens_fiction` `-2.37`), inflando la métrica. Además, `hashtag_count` (`-0.79`) reflejaba diferencias de catalogación entre consultas por ISBN vs. búsqueda general.
   - Se filtró `negatives_sampler.py` a **ficción adulta únicamente** y se removió `hashtag_count` de `train.py`.
3. **Ablación de género del autor (con Wikidata activo en negativos):**
   - Al consultar Wikidata también en negativos, `unknown` quedó balanceado (`30` negativos vs `25` bestsellers).
   - `random_forest` con género: `ROC-AUC = 0.7980`; `random_forest_no_gender`: `ROC-AUC = 0.8037`. El género del autor no agrega poder predictivo real frente a la temática/subgénero.

## Tramo 3: NLP sobre Sinopsis Reales (`Open Library Works`)
1. **Cobertura de sinopsis:** `553` de `660` libros (`~83.8%`) contaban con descripción en `/works/{id}.json` (`407` train / `146` test).
2. **Comparativa predictiva en el mismo split temporal (`>= 2018`):**
   - Solo sinopsis (TF-IDF): `ROC-AUC = 0.6519` (`PR-AUC = 0.5555`).
   - Solo hashtags: `ROC-AUC = 0.6866` (`PR-AUC = 0.6270`).
   - Combinado (Sinopsis + Hashtags + Páginas): `ROC-AUC = 0.7170` (`PR-AUC = 0.6743`).
3. **Tópicos latentes (NMF, 8 tópicos):** El tópico policial/detectives (`case, alex, killer, murder, cross, detective`) concentró 75% de bestsellers (`51` vs `17`), mientras que el tópico de ciencia ficción/guerra (`80` vs `40`) y drama familiar amplio (`98` vs `44`) predominaron en comparables. Se detectaron dos limitaciones para futuras iteraciones: menciones de `"NYT bestselling author"` en algunas contratapas (tópico 1) y 12 sinopsis en español/francés (tópico 4).
