"""Sample comparable adult-fiction non-bestseller books per year from Open Library for Tramo 2."""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from src.data.wikidata_client import WikidataAuthorClient
from src.features.gender import resolve_author_gender
from src.features.tags import extract_clean_hashtags

OL_SEARCH_URL = "https://openlibrary.org/search.json"

NON_ADULT_SUBJECT_SUBSTRINGS = (
    "juvenile",
    "children",
    "young adult",
    "young_adult",
    "picture book",
    "middle grade",
    "teen",
    "school stories",
)


def _norm_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


def is_adult_fiction_candidate(subjects: list[str]) -> bool:
    """Exclude juvenile, children's, and YA books so negatives match NYT Adult Fiction."""
    joined = " | ".join(str(s).lower() for s in subjects)
    return not any(marker in joined for marker in NON_ADULT_SUBJECT_SUBSTRINGS)


def fetch_comparable_candidates(
    year: int,
    limit: int = 250,
    cache_dir: Path | str = "data/raw/openlibrary_negatives",
    session: requests.Session | None = None,
) -> list[dict[str, Any]]:
    """Query Open Library for English fiction works first published in `year`."""
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    cache_file = cache_path / f"fiction_adult_{year}.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))

    sess = session or requests.Session()
    sess.headers.update({"User-Agent": "BestsellersDSProject/0.5 (research)"})
    params = {
        "q": f"subject:fiction first_publish_year:{year}",
        "language": "eng",
        "limit": limit,
        "fields": "key,title,author_name,first_publish_year,number_of_pages_median,subject",
    }
    for attempt in range(2):
        try:
            resp = sess.get(OL_SEARCH_URL, params=params, timeout=15)
            resp.raise_for_status()
            docs = resp.json().get("docs", [])
            cache_file.write_text(json.dumps(docs, ensure_ascii=False, indent=2), encoding="utf-8")
            time.sleep(0.3)
            return docs
        except requests.RequestException as exc:
            if attempt == 0:
                time.sleep(2.0)
                continue
            print(f"Warning: Open Library negatives query failed for {year} ({exc}).")
            return []
    return []


def build_modeling_dataset(
    positives_path: Path | str = "data/processed/bestsellers_enriched.parquet",
    output_dir: Path | str = "data/processed",
    skip_wikidata: bool = False,
) -> pd.DataFrame:
    """Combine Tramo 1 positives (is_bestseller=1) with adult-fiction year-matched negatives (0)."""
    pos_raw = pd.read_parquet(positives_path)
    pos = pos_raw.drop_duplicates(subset=["published_year", "title", "author"]).copy()
    pos["is_bestseller"] = 1

    pos["hashtags"] = pos["hashtags"].fillna("").map(
        lambda s: "|".join(extract_clean_hashtags([t.lstrip("#").replace("_", " ") for t in s.split("|") if t]))
    )

    positive_title_keys = {_norm_key(t) for t in pos["title"].dropna()}
    year_counts = pos["published_year"].dropna().astype(int).value_counts().sort_index().to_dict()

    wd = None if skip_wikidata else WikidataAuthorClient()
    neg_rows: list[dict[str, Any]] = []

    for year, target_n in year_counts.items():
        print(f"Sampling {target_n} comparable adult-fiction non-bestsellers for {year}...", flush=True)
        docs = fetch_comparable_candidates(year=int(year), limit=max(250, target_n * 8))
        added = 0
        for doc in docs:
            if added >= target_n:
                break
            title = (doc.get("title") or "").strip()
            authors = doc.get("author_name") or []
            author = (authors[0] if authors else "").strip()
            pages = doc.get("number_of_pages_median")
            subjects = doc.get("subject") or []

            if not title or not author:
                continue
            if _norm_key(title) in positive_title_keys:
                continue
            if not isinstance(pages, int) or not (40 <= pages <= 1500):
                continue
            if not is_adult_fiction_candidate(subjects):
                continue

            tags = extract_clean_hashtags(subjects)
            if not tags:
                continue

            wd_gender = wd.get_author_gender(author).get("author_gender", "unknown") if wd else "unknown"
            gender, gender_src = resolve_author_gender(author, wd_gender)

            neg_rows.append(
                {
                    "published_year": int(year),
                    "title": title,
                    "author": author,
                    "number_of_pages": pages,
                    "hashtags": "|".join(tags),
                    "author_gender": gender,
                    "author_gender_source": gender_src,
                    "is_bestseller": 0,
                }
            )
            positive_title_keys.add(_norm_key(title))
            added += 1

    neg_df = pd.DataFrame(neg_rows)
    keep_cols = [
        "published_year",
        "title",
        "author",
        "number_of_pages",
        "hashtags",
        "author_gender",
        "author_gender_source",
        "is_bestseller",
    ]
    pos_clean = pos[[c for c in keep_cols if c in pos.columns]].copy()
    modeling_df = pd.concat([pos_clean, neg_df], ignore_index=True)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    modeling_df.to_parquet(out_path / "modeling_dataset.parquet", index=False)
    modeling_df.to_csv(out_path / "modeling_dataset.csv", index=False)

    print(
        f"\nSaved modeling_dataset: {len(modeling_df)} rows "
        f"(positives={int((modeling_df['is_bestseller']==1).sum())}, "
        f"negatives={int((modeling_df['is_bestseller']==0).sum())})"
    )
    return modeling_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Tramo 2: Build Adult-Fiction Bestseller vs Comparable dataset.")
    parser.add_argument("--positives", type=str, default="data/processed/bestsellers_enriched.parquet")
    parser.add_argument("--skip-wikidata", action="store_true", help="Use fast name heuristic only for negatives.")
    args = parser.parse_args()
    build_modeling_dataset(positives_path=args.positives, skip_wikidata=args.skip_wikidata)


if __name__ == "__main__":
    main()
