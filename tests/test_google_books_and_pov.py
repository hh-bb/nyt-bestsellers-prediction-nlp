from unittest.mock import MagicMock

from src.data.google_books_client import GoogleBooksClient
from src.features.pov import estimate_pov_from_snippet


def test_google_books_enrichment_parses_metadata(tmp_path):
    mock_session = MagicMock()
    resp = MagicMock()
    resp.status_code = 200
    resp.json.return_value = {
        "items": [
            {
                "volumeInfo": {
                    "pageCount": 342,
                    "categories": ["Fiction / Thrillers"],
                    "averageRating": 4.2,
                    "ratingsCount": 185,
                    "description": "<p>A dark mystery.</p>",
                },
                "accessInfo": {"viewability": "PARTIAL"},
                "searchInfo": {
                    "textSnippet": "<b>I walked</b> down the empty street and checked my watch before I opened the door."
                },
            }
        ]
    }
    mock_session.get.return_value = resp

    client = GoogleBooksClient(cache_dir=tmp_path, sleep_seconds=0, session=mock_session)
    res = client.enrich_book(title="Test", author="Author", isbn13="9780123456789")
    assert res["gb_page_count"] == 342
    assert res["gb_average_rating"] == 4.2
    assert res["gb_viewability"] == "PARTIAL"
    assert "<b>" not in res["gb_text_snippet"]


def test_google_books_graceful_429_degradation(tmp_path):
    mock_session = MagicMock()
    resp = MagicMock()
    resp.status_code = 429
    mock_session.get.return_value = resp

    client = GoogleBooksClient(cache_dir=tmp_path, sleep_seconds=0, session=mock_session)
    res = client.enrich_book(title="Test", author="Author")
    assert res["gb_page_count"] is None
    assert res["gb_text_snippet"] == ""


def test_pov_detector_filters_front_matter_and_detects_first_vs_third():
    front_matter = "Acknowledgments: I would like to thank my editor and my family for helping me finish this book over five years."
    assert estimate_pov_from_snippet(front_matter) == "unknown"

    first_p = (
        "I stepped off the train into the cold rain, pulled my coat tighter around my shoulders, "
        "and told myself I would never look back at the house I left behind."
    )
    assert estimate_pov_from_snippet(first_p) == "first_person"

    third_p = (
        "She stepped off the train into the cold rain, pulled her coat tighter around her shoulders, "
        "and told herself she would never look back at the house they had left behind."
    )
    assert estimate_pov_from_snippet(third_p) == "third_person"
