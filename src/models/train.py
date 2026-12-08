"""Tramo 2: Train, evaluate, and run gender-ablation check for Bestseller vs Comparable Adult Fiction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

FEATURE_COLUMNS = ["number_of_pages", "title_word_count", "author_gender", "hashtags_text"]


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create leak-free intrinsic book features (excluding API tag-count artifacts)."""
    out = df.copy()
    out["hashtags_text"] = out["hashtags"].fillna("").astype(str).str.replace("|", " ", regex=False)
    out["title_word_count"] = out["title"].fillna("").astype(str).map(lambda s: len(s.split()))
    out["author_gender"] = out["author_gender"].fillna("unknown").astype(str)
    out["number_of_pages"] = pd.to_numeric(out["number_of_pages"], errors="coerce")
    return out


def build_preprocessor(include_gender: bool = True, max_tfidf_features: int = 80) -> ColumnTransformer:
    numeric_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    transformers: list[tuple[str, Any, Any]] = [
        ("num", numeric_pipe, ["number_of_pages", "title_word_count"]),
        ("tags", TfidfVectorizer(max_features=max_tfidf_features, min_df=2), "hashtags_text"),
    ]
    if include_gender:
        transformers.insert(1, ("cat", OneHotEncoder(handle_unknown="ignore"), ["author_gender"]))
    return ColumnTransformer(transformers=transformers)


def train_and_evaluate(
    dataset_path: Path | str = "data/processed/modeling_dataset.parquet",
    split_year: int = 2018,
    reports_dir: Path | str = "reports",
) -> dict[str, Any]:
    df = pd.read_parquet(dataset_path)
    df = prepare_features(df)

    train_df = df[df["published_year"] < split_year].copy()
    test_df = df[df["published_year"] >= split_year].copy()
    if train_df.empty or test_df.empty:
        raise ValueError(f"Temporal split at {split_year} produced empty train or test set.")

    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df["is_bestseller"].astype(int)
    X_test = test_df[FEATURE_COLUMNS]
    y_test = test_df["is_bestseller"].astype(int)

    models = {
        "logistic_regression": Pipeline(
            [("prep", build_preprocessor(include_gender=True)), ("clf", LogisticRegression(max_iter=1000, random_state=42))]
        ),
        "random_forest": Pipeline(
            [
                ("prep", build_preprocessor(include_gender=True)),
                ("clf", RandomForestClassifier(n_estimators=300, max_depth=10, random_state=42)),
            ]
        ),
        "random_forest_no_gender": Pipeline(
            [
                ("prep", build_preprocessor(include_gender=False)),
                ("clf", RandomForestClassifier(n_estimators=300, max_depth=10, random_state=42)),
            ]
        ),
    }

    metrics_summary: dict[str, Any] = {
        "split_year": split_year,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "gender_distribution_by_class": (
            df.groupby("is_bestseller")["author_gender"].value_counts().unstack(fill_value=0).to_dict()
        ),
        "models": {},
    }

    rep_path = Path(reports_dir)
    fig_path = rep_path / "figures"
    fig_path.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 5.5))

    for name, pipe in models.items():
        pipe.fit(X_train, y_train)
        probs = pipe.predict_proba(X_test)[:, 1]
        preds = (probs >= 0.5).astype(int)

        metrics_summary["models"][name] = {
            "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
            "pr_auc": round(float(average_precision_score(y_test, probs)), 4),
            "accuracy": round(float(accuracy_score(y_test, preds)), 4),
            "f1": round(float(f1_score(y_test, preds)), 4),
            "confusion_matrix": confusion_matrix(y_test, preds).tolist(),
        }

        if name != "random_forest_no_gender":
            fpr, tpr, _ = roc_curve(y_test, probs)
            ax.plot(fpr, tpr, label=f"{name} (AUC={metrics_summary['models'][name]['roc_auc']:.3f})")

    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="random (0.500)")
    ax.set_title(f"ROC Curve on Held-Out Years (>= {split_year}) — Adult Fiction Only")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_path / "roc_curve.png", dpi=150)
    plt.close(fig)

    lr_pipe = models["logistic_regression"]
    feat_names = lr_pipe.named_steps["prep"].get_feature_names_out()
    coefs = lr_pipe.named_steps["clf"].coef_[0]
    signals_df = pd.DataFrame({"feature": feat_names, "log_odds_coef": coefs}).sort_values(
        "log_odds_coef", ascending=False
    )
    signals_df.to_csv(rep_path / "top_feature_signals.csv", index=False)

    (rep_path / "model_metrics.json").write_text(
        json.dumps(metrics_summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(metrics_summary, indent=2))
    return metrics_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Tramo 2: Train and evaluate predictive models.")
    parser.add_argument("--dataset", type=str, default="data/processed/modeling_dataset.parquet")
    parser.add_argument("--split-year", type=int, default=2018)
    args = parser.parse_args()
    train_and_evaluate(dataset_path=args.dataset, split_year=args.split_year)


if __name__ == "__main__":
    main()
