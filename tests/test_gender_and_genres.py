import pandas as pd

from src.data.kaggle_loader import normalize_kaggle_dataframe, parse_genres_field
from src.features.gender import extract_first_name, resolve_author_gender


def test_extract_first_name_skips_initials():
    assert extract_first_name("J.K. Rowling") == ""
    assert extract_first_name("Sally Rooney") == "Sally"
    assert extract_first_name("Jane Doe, John Smith") == "Jane"


def test_resolve_author_gender_prefers_wikidata_and_tracks_source():
    assert resolve_author_gender("Alex Morgan", "female") == ("female", "wikidata")
    gender, src = resolve_author_gender("J.K. Rowling", "unknown")
    assert gender == "unknown"
    assert src == "unknown"


def test_parse_genres_field_handles_list_string():
    assert parse_genres_field("['Fiction', 'Mystery', 'Thriller']") == ["Fiction", "Mystery", "Thriller"]
    raw = pd.DataFrame(
        [{"title": "Book", "author": "Author", "genres": "['Fantasy', 'Young Adult']"}]
    )
    norm = normalize_kaggle_dataframe(raw)
    assert norm.loc[0, "source_genres_list"] == ["Fantasy", "Young Adult"]
