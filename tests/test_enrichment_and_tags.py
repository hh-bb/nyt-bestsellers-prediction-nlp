from src.features.tags import extract_clean_hashtags, normalize_subject


def test_normalize_subject_filters_library_noise_and_leakage():
    assert normalize_subject("nyt:hardcover-fiction=2025-05-04") is None
    assert normalize_subject("New York Times bestseller") is None
    assert normalize_subject("New York Times reviewed") is None
    assert normalize_subject("Protected DAISY") is None
    assert normalize_subject("Fiction") is None
    assert normalize_subject("Working class women") == "#working_class_women"
    assert normalize_subject("Fiction, thrillers, general") == "#thriller"


def test_extract_clean_hashtags_deduplicates():
    raw = [
        "nyt:bestseller=2024",
        "New York Times bestseller",
        "Working class women",
        "working class women",
        "Family relationships (Fiction)",
        "Accessible book",
    ]
    tags = extract_clean_hashtags(raw)
    assert tags == ["#working_class_women", "#family_relationships"]
