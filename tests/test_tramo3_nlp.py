import pandas as pd

from src.data.descriptions_enricher import clean_description
from src.models.nlp_themes import search_books_by_theme


def test_clean_description_strips_markdown_links_and_urls():
    raw = {"type": "/type/text", "value": "A novel about [survival](https://example.com) and hope. See http://ol.org"}
    cleaned = clean_description(raw)
    assert cleaned == "A novel about survival and hope. See"


def test_search_books_by_theme_ranks_relevant_synopsis_first():
    df = pd.DataFrame(
        [
            {"title": "Space Battle", "author": "A", "published_year": 2019, "is_bestseller": 0, "hashtags": "#sci_fi", "work_description": "Starships fight across distant galaxies."},
            {"title": "Hard Times", "author": "B", "published_year": 2019, "is_bestseller": 1, "hashtags": "#family", "work_description": "A poor woman struggles to raise her family in poverty."},
        ]
    )
    res = search_books_by_theme(df, query="poor woman survival poverty", top_k=2)
    assert res.iloc[0]["title"] == "Hard Times"
