"""Automatic Kaggle dataset downloader and schema normalizer via kagglehub."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pandas as pd

KAGGLE_PRESETS = {
    "goodreads_2024": "krisbruurs/goodreads-choice-awards-2024-books",
    "nyt_fiction": "sujaykapadnis/new-york-times-bestsellers",
    "amazon_500": "shambhurajejagadale/amazon-bestselling-books-dataset-500-books",
}


def find_primary_tabular_file(folder: Path) -> Path:
    candidates = list(folder.rglob("*.csv")) + list(folder.rglob("*.tsv"))
    if not candidates:
        raise FileNotFoundError(f"No CSV/TSV files found in {folder}")
    return max(candidates, key=lambda p: p.stat().st_size)


def parse_genres_field(val: object) -> list[str]:
    """Parse list-like strings (e.g. "['Fiction', 'Romance']") or comma-separated genres."""
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return []
    text = str(val).strip()
    if not text or text.lower() in ("nan", "none", "[]"):
        return []
    if text.startswith("[") and text.endswith("]"):
        try:
            parsed = ast.literal_eval(text)
            if isinstance(parsed, list):
                return [str(x).strip() for x in parsed if str(x).strip()]
        except (ValueError, SyntaxError):
            pass
    return [p.strip() for p in re.split(r"[,|;]", text) if p.strip()]


def normalize_kaggle_dataframe(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Map heterogeneous Kaggle book CSV columns onto the unified pipeline schema."""
    col_map = {c.lower().strip(): c for c in raw_df.columns}

    def _pick(*aliases: str) -> str | None:
        for a in aliases:
            if a in col_map:
                return col_map[a]
        return None

    c_title = _pick("title", "book_title", "name", "book")
    c_author = _pick("author", "authors", "writer")
    if not c_title or not c_author:
        raise ValueError(f"Dataset must have title and author columns. Found: {list(raw_df.columns)}")

    c_year = _pick("publication_year", "year", "published_year", "first_publish_year")
    c_date = _pick("published_date", "week", "date")
    c_cat = _pick("category", "list_name", "main_genre", "genre")
    c_genres = _pick("genres", "genre", "category", "subjects")
    c_isbn13 = _pick("isbn13", "isbn_13", "primary_isbn13", "isbn")
    c_isbn10 = _pick("isbn10", "isbn_10", "primary_isbn10")
    c_pages = _pick("num_pages", "number_of_pages", "pages", "page_count")
    c_rating = _pick("rating", "average_rating", "user rating", "user_rating")
    c_ratings_cnt = _pick("num_ratings", "ratings_count", "rating_count")
    c_reviews_cnt = _pick("num_reviews", "reviews_count", "review_count", "reviews")
    c_rank = _pick("rank", "best_rank")
    c_weeks = _pick("weeks_on_list", "total_weeks")
    c_desc = _pick("description", "summary")

    out = pd.DataFrame()
    out["title"] = raw_df[c_title].astype(str).str.strip()
    out["author"] = raw_df[c_author].astype(str).str.strip()

    if c_year:
        out["published_year"] = pd.to_numeric(raw_df[c_year], errors="coerce").astype("Int64")
    elif c_date:
        parsed_dt = pd.to_datetime(raw_df[c_date], errors="coerce")
        out["published_year"] = parsed_dt.dt.year.astype("Int64")
    else:
        out["published_year"] = pd.Series(pd.NA, index=raw_df.index, dtype="Int64")

    out["published_date"] = raw_df[c_date].astype(str) if c_date else out["published_year"].astype(str)
    cat_vals = raw_df[c_cat].astype(str).str.strip() if c_cat else pd.Series("general", index=raw_df.index)
    out["list_name"] = cat_vals
    out["list_name_encoded"] = cat_vals.str.lower().str.replace(r"[^a-z0-9]+", "-", regex=True).str.strip("-")
    out["source_genres_list"] = (
        raw_df[c_genres].map(parse_genres_field) if c_genres else [[] for _ in range(len(raw_df))]
    )

    out["primary_isbn13"] = (
        raw_df[c_isbn13].astype(str).map(lambda x: re.sub(r"[^0-9]", "", x) if len(re.sub(r"[^0-9]", "", x)) == 13 else "")
        if c_isbn13
        else ""
    )
    out["primary_isbn10"] = raw_df[c_isbn10].astype(str).str.strip() if c_isbn10 else ""
    out["rank"] = pd.to_numeric(raw_df[c_rank], errors="coerce") if c_rank else None
    out["weeks_on_list"] = pd.to_numeric(raw_df[c_weeks], errors="coerce") if c_weeks else None
    out["description"] = raw_df[c_desc].astype(str).str.strip() if c_desc else ""

    out["source_pages"] = pd.to_numeric(raw_df[c_pages], errors="coerce") if c_pages else None
    out["source_rating"] = pd.to_numeric(raw_df[c_rating], errors="coerce") if c_rating else None
    out["source_ratings_count"] = pd.to_numeric(raw_df[c_ratings_cnt], errors="coerce") if c_ratings_cnt else None
    out["source_reviews_count"] = pd.to_numeric(raw_df[c_reviews_cnt], errors="coerce") if c_reviews_cnt else None
    return out


def load_kaggle_dataset(preset_or_slug: str = "goodreads_2024") -> pd.DataFrame:
    """Download a public Kaggle dataset via kagglehub and return normalized DataFrame."""
    import kagglehub

    slug = KAGGLE_PRESETS.get(preset_or_slug, preset_or_slug)
    local_dir = Path(kagglehub.dataset_download(slug))
    data_file = find_primary_tabular_file(local_dir)
    sep = "\t" if data_file.suffix.lower() == ".tsv" else ","
    raw_df = pd.read_csv(data_file, sep=sep)
    return normalize_kaggle_dataframe(raw_df)
