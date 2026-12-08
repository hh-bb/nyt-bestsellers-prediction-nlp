from unittest.mock import MagicMock

from src.data.nyt_client import NYTBooksClient, parse_overview_records


def test_parse_overview_records():
    sample_payload = {
        "results": {
            "published_date": "2025-05-04",
            "previous_published_date": "2025-04-27",
            "lists": [
                {
                    "list_name": "Hardcover Fiction",
                    "list_name_encoded": "hardcover-fiction",
                    "updated": "WEEKLY",
                    "books": [
                        {
                            "rank": 1,
                            "weeks_on_list": 3,
                            "title": "TEST BOOK",
                            "author": "Jane Doe",
                            "publisher": "Penguin",
                            "primary_isbn13": "9780123456789",
                            "primary_isbn10": "0123456789",
                            "description": "A gripping novel.",
                        }
                    ],
                }
            ],
        }
    }
    rows = parse_overview_records(sample_payload)
    assert len(rows) == 1
    assert rows[0]["published_year"] == 2025
    assert rows[0]["list_name_encoded"] == "hardcover-fiction"
    assert rows[0]["primary_isbn13"] == "9780123456789"


def test_walk_snapshots_uses_cache_and_steps_back(tmp_path):
    mock_session = MagicMock()
    resp1 = MagicMock()
    resp1.status_code = 200
    resp1.json.return_value = {
        "results": {"published_date": "2025-05-04", "previous_published_date": "2025-04-27", "lists": []}
    }
    resp2 = MagicMock()
    resp2.status_code = 200
    resp2.json.return_value = {
        "results": {"published_date": "2025-04-06", "previous_published_date": "2025-03-30", "lists": []}
    }
    mock_session.get.side_effect = [resp1, resp2]

    client = NYTBooksClient(api_key="dummy", cache_dir=tmp_path, sleep_seconds=0, session=mock_session)
    snaps = client.walk_snapshots(snapshots=2, step_weeks=4)
    assert len(snaps) == 2
    assert (tmp_path / "overview_2025-05-04.json").exists()
