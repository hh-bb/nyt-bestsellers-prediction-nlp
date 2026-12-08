"""Analyze page-count trends and top thematic hashtags by year and list category."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def compute_page_trends(
    df: pd.DataFrame,
    min_pages: int = 40,
    max_pages: int = 1500,
) -> pd.DataFrame:
    """Compute yearly median and interquartile page counts per category, deduplicating titles per year."""
    dedup = df.drop_duplicates(subset=["published_year", "list_name_encoded", "title", "author"]).copy()
    valid = dedup[dedup["number_of_pages"].between(min_pages, max_pages, inclusive="both")].copy()

    summary = (
        valid.groupby(["published_year", "list_name_encoded"], as_index=False)
        .agg(
            book_count=("title", "count"),
            pages_median=("number_of_pages", "median"),
            pages_p25=("number_of_pages", lambda s: s.quantile(0.25)),
            pages_p75=("number_of_pages", lambda s: s.quantile(0.75)),
            pages_mean=("number_of_pages", "mean"),
        )
        .sort_values(["list_name_encoded", "published_year"])
    )
    return summary


def compute_top_hashtags(df: pd.DataFrame, top_n: int = 30) -> pd.DataFrame:
    """Count frequency of thematic hashtags across unique book titles."""
    unique_books = df.drop_duplicates(subset=["title", "author"])
    counter: Counter[str] = Counter()
    for tags_str in unique_books["hashtags"].dropna():
        for tag in str(tags_str).split("|"):
            tag = tag.strip()
            if tag:
                counter[tag] += 1
    return pd.DataFrame(counter.most_common(top_n), columns=["hashtag", "book_count"])


def plot_page_trends(summary: pd.DataFrame, out_file: Path | str = "reports/figures/page_trends.png") -> None:
    top_lists = summary.groupby("list_name_encoded")["book_count"].sum().nlargest(4).index.tolist()
    subset = summary[summary["list_name_encoded"].isin(top_lists)]
    if subset.empty:
        return

    fig, ax = plt.subplots(figsize=(10, 5.5))
    for list_code, grp in subset.groupby("list_name_encoded"):
        ax.plot(grp["published_year"], grp["pages_median"], marker="o", label=list_code)
        ax.fill_between(grp["published_year"], grp["pages_p25"], grp["pages_p75"], alpha=0.15)

    ax.set_title("Bestsellers Page Count Trend (Median & IQR by Year)")
    ax.set_xlabel("Published Year")
    ax.set_ylabel("Number of Pages")
    ax.legend(title="NYT List", frameon=False)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()

    out_path = Path(out_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parquet_path = Path("data/processed/bestsellers_enriched.parquet")
    if not parquet_path.exists():
        raise FileNotFoundError("Run `python -m src.data.pipeline` first.")

    df = pd.read_parquet(parquet_path)
    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)

    trends = compute_page_trends(df)
    trends.to_csv(reports_dir / "page_trends_summary.csv", index=False)
    plot_page_trends(trends)

    themes = compute_top_hashtags(df)
    themes.to_csv(reports_dir / "top_themes_summary.csv", index=False)
    print("Generated reports/page_trends_summary.csv, reports/top_themes_summary.csv, and reports/figures/page_trends.png")


if __name__ == "__main__":
    main()
