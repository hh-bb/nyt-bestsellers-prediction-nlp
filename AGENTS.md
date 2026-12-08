# AGENTS.md — Bestsellers Data Science Project (ECC-Compatible)

## Project Overview
Modular Python Data Science project to collect, enrich, and analyze bestselling books (NYT Books API + Open Library + Wikidata), with future phases for predictive modeling (Bestseller vs. Comparable Non-Bestseller) and narrative POV analysis.

## Engineering & Data Science Rules
1. **No Data Leakage**: Never use post-publication outcome variables (current `rank`, `weeks_on_list`, `rating_count`, `review_count`) as predictors for bestseller status.
2. **Preserve Missingness Explicitly**: Never silently impute `author_gender` or `number_of_pages` with guesses without flagging `unknown` / missingness rates.
3. **Cache External API Calls**: All NYT, Open Library, and Wikidata responses must be cached under `data/raw/` so runs are resumable and respect rate limits.
4. **Test Before Shipping**: Every data transformation, subject cleaner, and schema parser must have unit tests under `tests/` using mocked payloads.
5. **Reproducibility**: All paths relative to project root; secrets only via `.env` (never committed).

## Standard Commands
- Run tests: `pytest -v` (or `python -m unittest discover -s tests`)
- Run Tramo 1 pipeline (example 12 snapshots, 4 weeks apart):
  `python -m src.data.pipeline --snapshots 12 --step-weeks 4`
- Run page trend analysis:
  `python -m src.analysis.page_trends`
