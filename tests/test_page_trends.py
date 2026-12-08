import pandas as pd

from src.analysis.page_trends import compute_page_trends, compute_top_hashtags


def test_compute_page_trends_deduplicates_and_filters_outliers():
    df = pd.DataFrame(
        [
            {"published_year": 2024, "list_name_encoded": "hardcover-fiction", "title": "Book A", "author": "A", "number_of_pages": 320, "hashtags": "#mystery|#thriller"},
            {"published_year": 2024, "list_name_encoded": "hardcover-fiction", "title": "Book A", "author": "A", "number_of_pages": 320, "hashtags": "#mystery|#thriller"},
            {"published_year": 2024, "list_name_encoded": "hardcover-fiction", "title": "Book B", "author": "B", "number_of_pages": 400, "hashtags": "#mystery"},
            {"published_year": 2024, "list_name_encoded": "hardcover-fiction", "title": "Box Set", "author": "C", "number_of_pages": 3000, "hashtags": ""},
        ]
    )
    summary = compute_page_trends(df)
    assert len(summary) == 1
    assert summary.iloc[0]["book_count"] == 2
    assert summary.iloc[0]["pages_median"] == 360.0

    themes = compute_top_hashtags(df)
    assert themes.iloc[0]["hashtag"] == "#mystery"
    assert themes.iloc[0]["book_count"] == 2
