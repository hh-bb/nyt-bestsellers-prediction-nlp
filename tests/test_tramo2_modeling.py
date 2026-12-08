from src.data.negatives_sampler import _norm_key, is_adult_fiction_candidate
from src.features.tags import normalize_subject


def test_leakage_and_foreign_noise_tags_removed():
    assert normalize_subject("amerikanisches_englisch") is None
    assert normalize_subject("ficcin") is None
    assert normalize_subject("romans_nouvelles") is None
    assert normalize_subject("New York Times bestseller") is None
    assert normalize_subject("Historical Fiction") == "#historical_fiction"


def test_norm_key_prevents_title_leakage_between_pos_and_neg():
    assert _norm_key("The Goldfinch: A Novel") == "the goldfinch a novel"
    assert _norm_key("  THE GOLDFINCH ") == "the goldfinch"


def test_is_adult_fiction_candidate_filters_juvenile_and_ya():
    assert is_adult_fiction_candidate(["Fiction", "Juvenile fiction", "Magic"]) is False
    assert is_adult_fiction_candidate(["Children's stories", "Adventure"]) is False
    assert is_adult_fiction_candidate(["Young adult fiction", "Romance"]) is False
    assert is_adult_fiction_candidate(["Mystery", "Thriller", "Psychological fiction"]) is True
