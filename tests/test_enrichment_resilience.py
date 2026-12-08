from unittest.mock import MagicMock

import requests

from src.data.openlibrary_client import OpenLibraryClient
from src.data.wikidata_client import WikidataAuthorClient


def test_openlibrary_handles_timeout_gracefully(tmp_path):
    mock_session = MagicMock()
    mock_session.get.side_effect = requests.ConnectTimeout("timed out")

    client = OpenLibraryClient(cache_dir=tmp_path, sleep_seconds=0, session=mock_session)
    res = client.enrich_book(title="Intermezzo", author="Sally Rooney")
    assert res["number_of_pages"] is None
    assert res["ol_subjects_raw"] == []


def test_wikidata_handles_timeout_gracefully(tmp_path):
    mock_session = MagicMock()
    mock_session.get.side_effect = requests.ConnectTimeout("timed out")

    client = WikidataAuthorClient(cache_dir=tmp_path, sleep_seconds=0, session=mock_session)
    res = client.get_author_gender("Sally Rooney")
    assert res["author_gender"] == "unknown"
