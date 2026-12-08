"""End-to-end Tramo 1 pipeline: Kaggle (or NYT) -> Open Library -> Google Books -> Wikidata + Gender fallback."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from src.data.goodreads_merger import merge_goodreads_csv
from src.data.google_books_client import GoogleBooksClient
from src.data.kaggle_loader import load_kaggle_dataset
from src.data.nyt_client import NYTBooksClient, parse_overview_records
from src.data.openlibrary_client import OpenLibraryClient
from src.data.wikidata_client import WikidataAuthorClient
from src.features.gender import resolve_author_gender
from src.features.pov import estimate_pov_from_snippet
from src.features.tags import extract_clean_hashtags


def _resolve_pages(row: pd.Series) -> tuple[int | None, str]:
    if pd.notna(row.get("source_pages")) and row.get("source_pages", 0) > 0:
        return int(row["source_pages"]), "base_dataset"
    if pd.notna(row.get("ol_pages")) and row.get("ol_pages", 0) > 0:
        return int(row["ol_pages"]), "open_library"
    if pd.notna(row.get("gb_page_count")) and row.get("gb_page_count", 0) > 0:
        return int(row["gb_page_count"]), "google_books"
    if pd.notna(row.get("gr_pages")) and row.get("gr_pages", 0) > 0:
        return int(row["gr_pages"]), "goodreads_extra"
    return None, "missing"


def sample_unique_books_per_year(
    df: pd.DataFrame,
    sample_per_year: int,
    random_state: int = 42,
) -> pd.DataFrame:
    """Sample up to N unique (title, author) pairs per published_year for balanced multi-year trends."""
    if "published_year" not in df.columns:
        return df
    uniq = df.drop_duplicates(subset=["published_year", "title", "author"])
    parts = [
        grp.sample(n=min(len(grp), sample_per_year), random_state=random_state)[
            ["published_year", "title", "author"]
        ]
        for _, grp in uniq.groupby("published_year")
    ]
    if not parts:
        return df.iloc[0:0].copy()
    sampled_keys = pd.concat(parts, ignore_index=True)
    return df.merge(sampled_keys, on=["published_year", "title", "author"], how="inner")


def run_pipeline(
    source: str = "kaggle",
    kaggle_dataset: str = "goodreads_2024",
    min_year: int | None = None,
    max_books: int | None = None,
    sample_per_year: int | None = None,
    snapshots: int = 12,
    step_weeks: int = 4,
    start_date: str | None = None,
    goodreads_csv: Path | str | None = None,
    use_google_books: bool = True,
    output_dir: Path | str = "data/processed",
) -> pd.DataFrame:
    load_dotenv()
    gb_key = os.getenv("GOOGLE_BOOKS_API_KEY", "")

    if source == "kaggle":
        df = load_kaggle_dataset(kaggle_dataset)
    elif source == "nyt":
        api_key = os.getenv("NYT_API_KEY", "")
        nyt = NYTBooksClient(api_key=api_key)
        raw_overviews = nyt.walk_snapshots(
            snapshots=snapshots,
            step_weeks=step_weeks,
            start_date=start_date,
        )
        records: list[dict] = []
        for payload in raw_overviews:
            records.extend(parse_overview_records(payload))
        df = pd.DataFrame(records)
    else:
        raise ValueError(f"Unsupported source: {source}")

    if df.empty:
        raise RuntimeError("No records returned from source.")

    if min_year is not None and "published_year" in df.columns:
        df = df[df["published_year"].fillna(0) >= min_year].copy()

    if sample_per_year is not None:
        df = sample_unique_books_per_year(df, sample_per_year=sample_per_year)
    elif max_books is not None:
        unique_keys = df[["title", "author"]].drop_duplicates().head(max_books)
        df = df.merge(unique_keys, on=["title", "author"], how="inner")

    ol = OpenLibraryClient()
    gb = GoogleBooksClient(api_key=gb_key) if use_google_books else None
    wd = WikidataAuthorClient()

    cols = ["title", "author", "primary_isbn13", "primary_isbn10"]
    if "source_genres_list" in df.columns:
        cols.append("source_genres_list")
    unique_books = df[cols].drop_duplicates(subset=["title", "author"])
    book_meta: dict[tuple[str, str], dict] = {}

    total = len(unique_books)
    for idx, (_, row) in enumerate(unique_books.iterrows(), start=1):
        key = (row["title"], row["author"])
        if idx % 10 == 0 or idx == total:
            print(f"Enriching book {idx}/{total}: {row['title'][:45]}", flush=True)

        ol_data = ol.enrich_book(
            title=row["title"],
            author=row["author"],
            isbn13=row["primary_isbn13"],
            isbn10=row["primary_isbn10"],
        )
        gb_data = (
            gb.enrich_book(
                title=row["title"],
                author=row["author"],
                isbn13=row["primary_isbn13"],
                isbn10=row["primary_isbn10"],
            )
            if gb
            else {}
        )

        base_genres = row.get("source_genres_list") if isinstance(row.get("source_genres_list"), list) else []
        combined_subjects = list(base_genres) + list(ol_data.get("ol_subjects_raw", [])) + list(gb_data.get("gb_categories", []))
        snippet = gb_data.get("gb_text_snippet", "")

        book_meta[key] = {
            "ol_pages": ol_data.get("number_of_pages"),
            "first_publish_year": ol_data.get("first_publish_year"),
            "hashtags": extract_clean_hashtags(combined_subjects),
            "gb_page_count": gb_data.get("gb_page_count"),
            "gb_average_rating": gb_data.get("gb_average_rating"),
            "gb_ratings_count": gb_data.get("gb_ratings_count"),
            "gb_viewability": gb_data.get("gb_viewability"),
            "gb_text_snippet": snippet,
            "pov_estimate": estimate_pov_from_snippet(snippet),
        }

    author_resolved: dict[str, tuple[str, str]] = {}
    for author in df["author"].dropna().unique():
        wd_res = wd.get_author_gender(author)
        author_resolved[author] = resolve_author_gender(author, wd_res.get("author_gender", "unknown"))

    for col in (
        "ol_pages",
        "first_publish_year",
        "gb_page_count",
        "gb_average_rating",
        "gb_ratings_count",
        "gb_viewability",
        "gb_text_snippet",
        "pov_estimate",
    ):
        df[col] = df.apply(lambda r: book_meta.get((r["title"], r["author"]), {}).get(col), axis=1)

    df["hashtags"] = df.apply(
        lambda r: "|".join(book_meta.get((r["title"], r["author"]), {}).get("hashtags", [])), axis=1
    )
    df["author_gender"] = df["author"].map(lambda a: author_resolved.get(a, ("unknown", "unknown"))[0])
    df["author_gender_source"] = df["author"].map(lambda a: author_resolved.get(a, ("unknown", "unknown"))[1])

    if "source_genres_list" in df.columns:
        df = df.drop(columns=["source_genres_list"])

    if goodreads_csv:
        df = merge_goodreads_csv(df, goodreads_csv)

    resolved = df.apply(_resolve_pages, axis=1)
    df["number_of_pages"] = [r[0] for r in resolved]
    df["pages_source"] = [r[1] for r in resolved]

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path / "bestsellers_enriched.parquet", index=False)
    df.to_csv(out_path / "bestsellers_enriched.csv", index=False)
    return df


def print_coverage_audit(df: pd.DataFrame) -> None:
    uniq = df.drop_duplicates(subset=["title", "author"])
    n = len(uniq)
    if n == 0:
        return
    print(f"\n--- Data Coverage Audit ({n} unique books, {len(df)} total rows) ---")
    print(f"Pages populated:        {uniq['number_of_pages'].notna().mean():.1%}")
    print(f"Author gender known:    {(uniq['author_gender'] != 'unknown').mean():.1%}")
    if "author_gender_source" in uniq.columns:
        src_counts = uniq["author_gender_source"].value_counts().to_dict()
        print(f"  -> Gender sources:    {src_counts}")
    print(f"Hashtags (>=1 tag):     {(uniq['hashtags'].fillna('') != '').mean():.1%}")
    print(f"Google Books rating:    {uniq['gb_average_rating'].notna().mean():.1%}")
    print(f"POV estimated (non-unk):{(uniq['pov_estimate'] != 'unknown').mean():.1%}")
    if "published_year" in uniq.columns:
        yr_counts = uniq["published_year"].value_counts().sort_index().to_dict()
        print(f"Books per year:         {yr_counts}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Tramo 1: Collect and enrich Bestsellers.")
    parser.add_argument("--source", choices=["kaggle", "nyt"], default="kaggle", help="Base data source.")
    parser.add_argument(
        "--kaggle-dataset",
        type=str,
        default="goodreads_2024",
        help="Preset (goodreads_2024, nyt_fiction, amazon_500) or Kaggle slug owner/dataset.",
    )
    parser.add_argument("--min-year", type=int, default=None, help="Filter rows from this year onwards.")
    parser.add_argument("--max-books", type=int, default=None, help="Cap unique books to enrich.")
    parser.add_argument(
        "--sample-per-year",
        type=int,
        default=None,
        help="Sample up to N unique books per year (recommended for multi-year datasets).",
    )
    parser.add_argument("--snapshots", type=int, default=12, help="NYT only: number of snapshots.")
    parser.add_argument("--step-weeks", type=int, default=4, help="NYT only: weeks per step.")
    parser.add_argument("--start-date", type=str, default=None, help="NYT only: YYYY-MM-DD start date.")
    parser.add_argument("--goodreads-csv", type=str, default=None, help="Optional extra Goodreads CSV to merge.")
    parser.add_argument("--skip-google-books", action="store_true", help="Skip Google Books enrichment.")
    args = parser.parse_args()

    df = run_pipeline(
        source=args.source,
        kaggle_dataset=args.kaggle_dataset,
        min_year=args.min_year,
        max_books=args.max_books,
        sample_per_year=args.sample_per_year,
        snapshots=args.snapshots,
        step_weeks=args.step_weeks,
        start_date=args.start_date,
        goodreads_csv=args.goodreads_csv,
        use_google_books=not args.skip_google_books,
    )
    print_coverage_audit(df)


if __name__ == "__main__":
    main()
