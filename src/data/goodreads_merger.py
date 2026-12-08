"""Optional Goodreads/Kaggle CSV merger using ISBN13 first, then normalized title+author."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd


def normalize_text_key(text: str) -> str:
    s = (text or "").lower().strip()
    s = re.sub(r"\(.*?\)", "", s)
    s = re.sub(r"[^a-z0-9\s]", "", s)
    return re.sub(r"\s+", " ", s).strip()


def normalize_isbn13(val: object) -> str:
    digits = re.sub(r"[^0-9]", "", str(val or ""))
    return digits if len(digits) == 13 else ""


def merge_goodreads_csv(df: pd.DataFrame, goodreads_csv: Path | str) -> pd.DataFrame:
    """
    Left-join a Goodreads CSV onto the NYT-enriched DataFrame.
    Detects common column aliases (isbn13, title, author, rating, num_ratings, num_reviews, num_pages, genres).
    """
    gr = pd.read_csv(goodreads_csv)
    col_map = {c.lower().strip(): c for c in gr.columns}

    def _pick(*aliases: str) -> str | None:
        for a in aliases:
            if a in col_map:
                return col_map[a]
        return None

    c_title = _pick("title", "book_title", "name")
    c_author = _pick("author", "authors")
    c_isbn13 = _pick("isbn13", "isbn_13", "isbn")
    c_rating = _pick("rating", "average_rating", "user rating")
    c_ratings_cnt = _pick("num_ratings", "ratings_count", "rating_count")
    c_reviews_cnt = _pick("num_reviews", "reviews_count", "review_count", "reviews")
    c_pages = _pick("num_pages", "number_of_pages", "pages")
    c_genres = _pick("genres", "genre", "category")

    out = df.copy()
    gr_clean = pd.DataFrame(index=gr.index)
    gr_clean["_isbn13"] = gr[c_isbn13].map(normalize_isbn13) if c_isbn13 else ""
    gr_clean["_title_key"] = gr[c_title].map(normalize_text_key) if c_title else ""
    gr_clean["_author_key"] = gr[c_author].map(normalize_text_key) if c_author else ""
    gr_clean["gr_rating"] = gr[c_rating] if c_rating else None
    gr_clean["gr_ratings_count"] = gr[c_ratings_cnt] if c_ratings_cnt else None
    gr_clean["gr_reviews_count"] = gr[c_reviews_cnt] if c_reviews_cnt else None
    gr_clean["gr_pages"] = gr[c_pages] if c_pages else None
    gr_clean["gr_genres"] = gr[c_genres].astype(str) if c_genres else None

    out["_isbn13"] = out["primary_isbn13"].map(normalize_isbn13)
    out["_title_key"] = out["title"].map(normalize_text_key)
    out["_author_key"] = out["author"].map(normalize_text_key)

    gr_cols = ["gr_rating", "gr_ratings_count", "gr_reviews_count", "gr_pages", "gr_genres"]

    # 1) Match by ISBN13 where available
    isbn_lookup = (
        gr_clean[gr_clean["_isbn13"] != ""]
        .drop_duplicates(subset=["_isbn13"])
        .set_index("_isbn13")[gr_cols]
    )
    # 2) Fallback match by normalized (title, author)
    ta_lookup = (
        gr_clean[(gr_clean["_title_key"] != "") & (gr_clean["_author_key"] != "")]
        .drop_duplicates(subset=["_title_key", "_author_key"])
        .set_index(["_title_key", "_author_key"])[gr_cols]
    )

    for col in gr_cols:
        out[col] = out["_isbn13"].map(isbn_lookup[col]) if not isbn_lookup.empty else None
        if not ta_lookup.empty:
            fallback_vals = out.set_index(["_title_key", "_author_key"]).index.map(ta_lookup[col])
            out[col] = out[col].combine_first(pd.Series(fallback_vals, index=out.index))

    out["gr_matched"] = out["gr_rating"].notna() | out["gr_pages"].notna()
    return out.drop(columns=["_isbn13", "_title_key", "_author_key"])
