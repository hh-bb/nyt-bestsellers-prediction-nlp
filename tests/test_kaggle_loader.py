import pandas as pd

from src.data.kaggle_loader import normalize_kaggle_dataframe


def test_normalize_kaggle_dataframe_maps_common_columns():
    raw = pd.DataFrame(
        [
            {
                "title": "Sample Novel",
                "author": "Jane Writer",
                "publication_year": 2024,
                "category": "Mystery & Thriller",
                "num_pages": 350,
                "rating": 4.25,
                "num_ratings": 12000,
                "isbn13": "978-0-12-345678-9",
            }
        ]
    )
    norm = normalize_kaggle_dataframe(raw)
    assert norm.loc[0, "title"] == "Sample Novel"
    assert norm.loc[0, "published_year"] == 2024
    assert norm.loc[0, "list_name_encoded"] == "mystery-thriller"
    assert norm.loc[0, "primary_isbn13"] == "9780123456789"
    assert norm.loc[0, "source_pages"] == 350
