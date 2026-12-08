# 📚 NYT Bestsellers Prediction & Editorial NLP · Predicción de Bestsellers y NLP Editorial

[🇬🇧 Read in English](#en) | [🇦🇷 Leer en Español](#es)

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML_%26_NLP-F7931E?style=flat&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![pandas](https://img.shields.io/badge/pandas-Data_Pipeline-150458?style=flat&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![Dataset: NYT](https://img.shields.io/badge/Dataset-NYT_Fiction_(Kaggle)-20BEFF?style=flat&logo=kaggle&logoColor=white)](https://www.kaggle.com/datasets/sujaykapadnis/new-york-times-bestsellers)
[![Open Library](https://img.shields.io/badge/Enrichment-Open_Library_%26_Wikidata-4B8BBE?style=flat)](https://openlibrary.org/developers/api)
[![Tests](https://img.shields.io/badge/Tests-19_Unit_Tests-success.svg)](tests/)
[![Status: Portfolio](https://img.shields.io/badge/Status-End--to--End_DS_Project-blue.svg)](#limitations--limitaciones)

---

<a id="en"></a>
## 🇬🇧 English Version

### 👤 Author
Horacio Bonafina

### 📌 Overview
End-to-end Data Science and NLP pipeline that builds, enriches, and audits a multi-source dataset of **New York Times Adult Fiction Bestsellers (2010–2020)** against year-matched comparable non-bestsellers from Open Library.

Rather than relying on static Kaggle CSVs alone, the project implements a **waterfall enrichment architecture** (Open Library + Wikidata + `gender-guesser` + Open Library Works synopses), enforces **strict temporal validation** (training on `2010–2017`, testing on `2018–2020`), and documents empirical bias/leakage audits—showing how removing juvenile/YA negative-sampling bias and post-hoc catalog tags shifts performance from an inflated `0.84` to an honest **`0.80` ROC-AUC**.

### 🏆 Key Results (Held-out Test Years: 2018–2020)

#### 1. Bestseller vs. Comparable Adult Fiction (`train_rows = 480`, `test_rows = 180`)
| Model | ROC-AUC | PR-AUC | Accuracy | F1 |
|---|---|---|---|---|
| Logistic Regression (baseline) | 0.7826 | 0.7743 | 0.7167 | 0.7182 |
| Random Forest (with author gender) | 0.7980 | 0.8083 | 0.7000 | 0.7300 |
| **Random Forest (without author gender)** | **0.8037** | **0.8058** | **0.7056** | **0.7310** |

- **Author Gender Ablation:** Once Wikidata coverage was balanced across both classes (`unknown`: 30 negatives vs. 25 bestsellers), removing `author_gender` slightly *improved* ROC-AUC (`0.7980 → 0.8037`), proving that thematic subgenre—not author gender—drives predictability.
- **Page Count Trend (2010–2020):** Median NYT fiction length remained stable between **384 and 426 pages** across the decade (peaking at **464** in 2015), with low standalone predictive weight (`-0.075` log-odds).

#### 2. Synopsis NLP vs. Library Hashtags (`train_rows = 407`, `test_rows = 146` with valid synopses)
| Feature Set (Random Forest) | ROC-AUC | PR-AUC |
|---|---|---|
| Synopsis only (`work_description` TF-IDF) | 0.6519 | 0.5555 |
| Hashtags only (clean Open Library subjects) | 0.6866 | 0.6270 |
| **Combined (Synopsis + Hashtags + Pages)** | **0.7170** | **0.6743** |

- **NMF Topic Discovery (`reports/nlp_topics.csv`):** Detective/crime fiction (`case, alex, killer, murder, cross, detective`) concentrated **75% bestsellers** (51 vs. 17), whereas sci-fi/war (40 vs. 80) and broad family drama (44 vs. 98) were more prevalent in comparable non-bestsellers.

### 🧭 Methodology & Bias Audits
1. **Stratified Multi-Year Sampling (`--sample-per-year 30`):** Collected 327 unique NYT Fiction bestsellers across 2010–2020 (`82.0%` pages, `92.4%` author gender, `86.9%` hashtags).
2. **Leakage Removal:** Blocked post-hoc Open Library tags (`#new_york_times_bestseller`, `#new_york_times_reviewed`, award tags) and non-English cataloging noise (`#amerikanisches_englisch`, `#ficcin`).
3. **Population Bias Fix:** Excluded juvenile, children's, and YA titles from Open Library negatives so the classifier compares **Adult Fiction vs. Adult Fiction** (reducing inflated `0.84` AUC to honest `0.79–0.80`).
4. **Temporal Split:** Strict chronological split (`< 2018` train, `>= 2018` test) with zero post-publication outcome variables (`rank`, `weeks_on_list`, `rating_count`).

### 📁 Project Structure
```
├── README.md
├── AGENTS.md                           # Engineering & anti-leakage rules (ECC-compatible)
├── docs/
│   └── DECISIONS.md                    # Full architecture & bias audit decision log
├── pyproject.toml
├── requirements.txt
├── src/
│   ├── data/
│   │   ├── kaggle_loader.py            # Automatic KaggleHub loader & schema normalizer
│   │   ├── openlibrary_client.py       # ISBN + work median fallback with caching & retries
│   │   ├── wikidata_client.py          # P21 gender lookup prioritizing writer occupations (P106)
│   │   ├── google_books_client.py      # Optional metadata & snippet enrichment
│   │   ├── negatives_sampler.py        # Year-matched Adult Fiction non-bestseller sampler
│   │   ├── descriptions_enricher.py    # Open Library Works synopsis fetcher
│   │   └── pipeline.py                 # Tramo 1 CLI orchestrator & coverage audit
│   ├── features/
│   │   ├── tags.py                     # Leakage-free subject-to-hashtag normalizer
│   │   ├── gender.py                   # Wikidata + gender-guesser with explicit source tracking
│   │   └── pov.py                      # Experimental front-matter-aware POV heuristic
│   ├── analysis/
│   │   └── page_trends.py              # Annual median/IQR page trends & top hashtags
│   └── models/
│       ├── train.py                    # Temporal split training, ROC/PR metrics & gender ablation
│       └── nlp_themes.py               # NMF topic modeling, semantic theme search & NLP comparison
├── tests/                              # 19 unit tests (mocked APIs & leakage checks)
└── reports/
    ├── page_trends_summary.csv
    ├── top_themes_summary.csv
    ├── model_metrics.json
    ├── top_feature_signals.csv
    ├── nlp_topics.csv
    ├── nlp_model_metrics.json
    └── figures/
        ├── page_trends.png
        └── roc_curve.png
```

### ▶️ How to Run
```bash
python -m venv .venv
source .venv/bin/activate   # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest -v

# Stage 1: Collect & enrich 2010–2020 NYT Fiction sample + page trends
python -m src.data.pipeline --source kaggle --kaggle-dataset nyt_fiction --min-year 2010 --sample-per-year 30 --skip-google-books
python -m src.analysis.page_trends

# Stage 2: Sample Adult Fiction negatives + temporal predictive modeling
python -m src.data.negatives_sampler
python -m src.models.train --split-year 2018

# Stage 3: Synopsis NLP, NMF topics & semantic theme query
python -m src.data.descriptions_enricher
python -m src.models.nlp_themes --query "poor woman family survival struggle"
```

### 📊 Visualizations
![ROC Curve](reports/figures/roc_curve.png)
![Page Trends](reports/figures/page_trends.png)

### ⚠️ Limitations
- **POV Detection:** Unauthenticated Google Books API queries hit `429` limits and lacked body snippets (`0%` coverage on 2024 titles); narrative POV remains out of scope without full-text/preview access.
- **Residual Textual Leakage in Synopses:** NMF Topic 1 (`new, york, times, bestselling, author`) shows that some Open Library blurbs reference prior NYT bestseller status.
- **Sample Size:** `327` positives + `330` negatives across 11 years is a clean proof of concept; scaling `--sample-per-year` or adding Goodreads/publisher features would further stabilize estimates.

---

<a id="es"></a>
## 🇦🇷 Versión en Español

### 👤 Autor
Horacio Bonafina

### 📌 Descripción General
Pipeline completo de Ciencia de Datos y NLP que construye, enriquece y audita un dataset multi-fuente de **Bestsellers de Ficción Adulta del New York Times (2010–2020)** frente a libros comparables del mismo año que no ingresaron a la lista.

En lugar de depender de un único CSV estático, el proyecto implementa un **enriquecimiento en cascada** (Open Library + Wikidata + `gender-guesser` + sinopsis de Open Library Works), aplica **validación temporal estricta** (entrenamiento `2010–2017`, evaluación `2018–2020`) y documenta auditorías empíricas de sesgo y *data leakage*, mostrando cómo limpiar libros juveniles y etiquetas *post-hoc* lleva el rendimiento de un `0,84` inflado a un **`0,80` ROC-AUC honesto**.

### 🏆 Resultados Clave (Años de Test: 2018–2020)

#### 1. Bestseller vs. Ficción Adulta Comparable (`train = 480`, `test = 180`)
| Modelo | ROC-AUC | PR-AUC | Accuracy | F1 |
|---|---|---|---|---|
| Regresión Logística (*baseline*) | 0,7826 | 0,7743 | 0,7167 | 0,7182 |
| Random Forest (con género del autor) | 0,7980 | 0,8083 | 0,7000 | 0,7300 |
| **Random Forest (sin género del autor)** | **0,8037** | **0,8058** | **0,7056** | **0,7310** |

- **Prueba de ablación de género:** al equilibrar Wikidata en ambas clases (`unknown`: 30 negativos vs. 25 bestsellers), quitar `author_gender` mejoró levemente el ROC-AUC (`0,7980 → 0,8037`), demostrando que la señal real está en la temática y no en el género del autor.
- **Tendencia de páginas (2010–2020):** la mediana se mantuvo estable entre **384 y 426 páginas** (pico en 2015 de **464**), con peso predictivo casi nulo por sí sola (`-0,075` log-odds).

#### 2. NLP sobre Sinopsis vs. Hashtags (`train = 407`, `test = 146` con sinopsis válida)
| Conjunto de Features (Random Forest) | ROC-AUC | PR-AUC |
|---|---|---|
| Solo sinopsis (`work_description` TF-IDF) | 0,6519 | 0,5555 |
| Solo hashtags (temas limpios de Open Library) | 0,6866 | 0,6270 |
| **Combinado (Sinopsis + Hashtags + Páginas)** | **0,7170** | **0,6743** |

- **Tópicos latentes NMF (`reports/nlp_topics.csv`):** el tópico policial/detectives (`case, alex, killer, murder, cross, detective`) concentró **75% de bestsellers** (51 vs. 17), mientras que ciencia ficción/guerra (40 vs. 80) y drama familiar amplio (44 vs. 98) predominaron en los comparables.

### 🧭 Metodología y Auditorías
1. **Muestreo estratificado por año (`--sample-per-year 30`):** 327 libros únicos 2010–2020 (`82,0%` páginas, `92,4%` género del autor, `86,9%` hashtags).
2. **Eliminación de *Data Leakage*:** bloqueo de etiquetas *post-hoc* (`#new_york_times_bestseller`, `#new_york_times_reviewed`, premios) y ruido multilingüe (`#amerikanisches_englisch`, `#ficcin`).
3. **Corrección de sesgo poblacional:** exclusión de ficción infantil/juvenil/YA en los negativos de Open Library para comparar **Ficción Adulta vs. Ficción Adulta**.
4. **Split temporal estricto:** entrenamiento en `< 2018` y test en `>= 2018`, sin variables posteriores a la publicación (`rank`, `weeks_on_list`).

### ▶️ Cómo Ejecutarlo
```bash
python -m venv .venv
source .venv/bin/activate   # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest -v

# Tramo 1: Recolección 2010–2020 y Tendencias
python -m src.data.pipeline --source kaggle --kaggle-dataset nyt_fiction --min-year 2010 --sample-per-year 30 --skip-google-books
python -m src.analysis.page_trends

# Tramo 2: Negativos comparables (ficción adulta) y Modelo Predictivo
python -m src.data.negatives_sampler
python -m src.models.train --split-year 2018

# Tramo 3: Sinopsis reales, Tópicos NMF y Buscador Semántico
python -m src.data.descriptions_enricher
python -m src.models.nlp_themes --query "poor woman family survival struggle"
```

### ⚠️ Limitaciones
- **Persona narrativa (1ª vs. 3ª):** Google Books sin API key devolvió `429` y ausencia de fragmentos útiles (`0%` en títulos recientes), por lo que quedó fuera del alcance sin acceso a textos/previews completos.
- **Leakage residual en sinopsis:** el Tópico 1 de NMF (`new, york, times, bestselling, author`) refleja menciones en contratapas a la trayectoria previa del autor.
- **Escala:** `327` positivos + `330` negativos funcionan como prueba de concepto sólida; ampliar `--sample-per-year` o sumar editoriales/Goodreads daría mayor estabilidad.

---

<a id="limitations--limitaciones"></a>
## 📌 Note · Nota
**🇬🇧** Research & portfolio project exploring editorial trends and predictive modeling on public book metadata.  
**🇦🇷** Proyecto de investigación y portfolio orientado a tendencias editoriales y modelado predictivo sobre metadatos públicos de libros.
