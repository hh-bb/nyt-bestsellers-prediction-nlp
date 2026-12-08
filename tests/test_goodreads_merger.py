import pandas as pd

from src.data.goodreads_merger import merge_goodreads_csv


def test_merge_goodreads_by_isbn_and_title_author_fallback(tmp_path):
    gr_csv = tmp_path / "goodreads.csv"
    pd.DataFrame(
        [
            {"isbn13": "9780123456789", "title": "Book One", "author": "Author A", "rating": 4.3, "num_pages": 310},
            {"isbn13": "", "title": "Book Two (Special Edition)", "author": "Author B", "rating": 3.9, "num_pages": 250},
        ]
    ).to_csv(gr_csv, index=False)

    nyt_df = pd.DataFrame(
        [
            {"title": "BOOK ONE", "author": "Author A", "primary_isbn13": "9780123456789"},
            {"title": "Book Two", "author": "Author B", "primary_isbn13": "9999999999999"},
            {"title": "Unmatched Book", "author": "Author C", "primary_isbn13": ""},
        ]
    )

    merged = merge_goodreads_csv(nyt_df, gr_csv)
    assert merged.loc[0, "gr_rating"] == 4.3
    assert merged.loc[1, "gr_rating"] == 3.9
    assert bool(merged.loc[2, "gr_matched"]) is False
