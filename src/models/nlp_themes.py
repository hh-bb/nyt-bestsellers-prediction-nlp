"""Tramo 3: Topic modeling (NMF), semantic theme search, and NLP vs Hashtags comparison."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import NMF
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def discover_latent_topics(
    df: pd.DataFrame,
    n_topics: int = 8,
    top_words: int = 8,
) -> pd.DataFrame:
    """Discover latent narrative themes from synopses using NMF."""
    valid = df[df["work_description"].fillna("").str.len() >= 40].copy()
    if len(valid) < n_topics * 2:
        raise ValueError("Not enough synopses to extract topics.")

    vec = TfidfVectorizer(max_features=1200, stop_words="english", min_df=3, max_df=0.7)
    X_tfidf = vec.fit_transform(valid["work_description"])
    nmf = NMF(n_components=n_topics, random_state=42, max_iter=400)
    W = nmf.fit_transform(X_tfidf)

    feature_names = vec.get_feature_names_out()
    valid["dominant_topic"] = W.argmax(axis=1)

    rows: list[dict[str, Any]] = []
    for topic_idx, comp in enumerate(nmf.components_):
        top_idx = comp.argsort()[-top_words:][::-1]
        keywords = ", ".join(feature_names[i] for i in top_idx)
        sub = valid[valid["dominant_topic"] == topic_idx]
        rows.append(
            {
                "topic_id": topic_idx,
                "keywords": keywords,
                "total_books": int(len(sub)),
                "bestsellers_count": int((sub["is_bestseller"] == 1).sum()),
                "non_bestsellers_count": int((sub["is_bestseller"] == 0).sum()),
            }
        )
    return pd.DataFrame(rows)


def search_books_by_theme(df: pd.DataFrame, query: str, top_k: int = 8) -> pd.DataFrame:
    """Rank books by semantic similarity between a free-text theme query and synopses + hashtags."""
    corpus = (
        df["work_description"].fillna("")
        + " "
        + df["hashtags"].fillna("").str.replace("|", " ", regex=False).str.replace("#", "", regex=False).str.replace("_", " ", regex=False)
    ).str.strip()

    vec = TfidfVectorizer(stop_words="english", max_features=3000)
    mat = vec.fit_transform(corpus)
    q_vec = vec.transform([query])
    sims = cosine_similarity(q_vec, mat).ravel()

    res = df[["title", "author", "published_year", "is_bestseller", "hashtags"]].copy()
    res["similarity"] = sims.round(4)
    return res.sort_values("similarity", ascending=False).head(top_k)


def compare_nlp_vs_hashtags(
    df: pd.DataFrame,
    split_year: int = 2018,
) -> dict[str, Any]:
    """Compare predictive power on books that have synopses: synopsis-only vs hashtags-only vs combined."""
    sub = df[df["work_description"].fillna("").str.len() >= 40].copy()
    sub["hashtags_text"] = sub["hashtags"].fillna("").str.replace("|", " ", regex=False)
    sub["number_of_pages"] = pd.to_numeric(sub["number_of_pages"], errors="coerce")

    train_df = sub[sub["published_year"] < split_year]
    test_df = sub[sub["published_year"] >= split_year]
    if train_df.empty or test_df.empty:
        return {"error": "Not enough rows with synopses across temporal split."}

    y_train = train_df["is_bestseller"].astype(int)
    y_test = test_df["is_bestseller"].astype(int)

    configs = {
        "synopsis_only_nlp": ColumnTransformer(
            [("nlp", TfidfVectorizer(stop_words="english", max_features=200, min_df=2), "work_description")]
        ),
        "hashtags_only": ColumnTransformer(
            [("tags", TfidfVectorizer(max_features=80, min_df=2), "hashtags_text")]
        ),
        "combined_nlp_hashtags_pages": ColumnTransformer(
            [
                ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), ["number_of_pages"]),
                ("tags", TfidfVectorizer(max_features=80, min_df=2), "hashtags_text"),
                ("nlp", TfidfVectorizer(stop_words="english", max_features=200, min_df=2), "work_description"),
            ]
        ),
    }

    results: dict[str, Any] = {"train_rows": int(len(train_df)), "test_rows": int(len(test_df)), "models": {}}
    for name, prep in configs.items():
        pipe = Pipeline([("prep", prep), ("clf", RandomForestClassifier(n_estimators=300, max_depth=10, random_state=42))])
        pipe.fit(train_df, y_train)
        probs = pipe.predict_proba(test_df)[:, 1]
        results["models"][name] = {
            "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
            "pr_auc": round(float(average_precision_score(y_test, probs)), 4),
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Tramo 3: NLP topic discovery and synopsis predictive comparison.")
    parser.add_argument("--input", type=str, default="data/processed/modeling_dataset_nlp.parquet")
    parser.add_argument("--split-year", type=int, default=2018)
    parser.add_argument("--query", type=str, default="poor woman family survival struggle")
    args = parser.parse_args()

    df = pd.read_parquet(args.input)
    rep_dir = Path("reports")
    rep_dir.mkdir(parents=True, exist_ok=True)

    topics = discover_latent_topics(df)
    topics.to_csv(rep_dir / "nlp_topics.csv", index=False)
    print("\n--- Discovered Latent Topics (NMF) ---")
    print(topics.to_string(index=False))

    matches = search_books_by_theme(df, query=args.query, top_k=5)
    print(f"\n--- Top Semantic Matches for '{args.query}' ---")
    print(matches[["title", "author", "is_bestseller", "similarity"]].to_string(index=False))

    comp = compare_nlp_vs_hashtags(df, split_year=args.split_year)
    (rep_dir / "nlp_model_metrics.json").write_text(json.dumps(comp, indent=2), encoding="utf-8")
    print("\n--- NLP vs Hashtags Predictive Comparison ---")
    print(json.dumps(comp, indent=2))


if __name__ == "__main__":
    main()
