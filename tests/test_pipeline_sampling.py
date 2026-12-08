import pandas as pd

from src.data.pipeline import sample_unique_books_per_year


def test_sample_unique_books_per_year_balances_years():
    rows = []
    for yr in (2010, 2011, 2012):
        for i in range(10):
            rows.append({"published_year": yr, "title": f"Book {yr}-{i}", "author": f"Author {i}"})
    df = pd.DataFrame(rows)
    sampled = sample_unique_books_per_year(df, sample_per_year=3, random_state=42)
    counts = sampled["published_year"].value_counts().to_dict()
    assert counts == {2010: 3, 2011: 3, 2012: 3}
