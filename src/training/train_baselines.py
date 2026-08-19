"""Train reproducible baselines and hybrid slang-enhanced multilingual models."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.data.normalizer import tokenize_multilingual
from src.features.feature_extractor import create_hybrid_feature_union


def evaluate(name: str, model: Any, frame: pd.DataFrame) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    subsets = [("overall", frame)] + [
        (lang, frame[frame["language"] == lang]) for lang in sorted(frame["language"].unique())
    ]
    for subset, data in subsets:
        if data.empty:
            continue
        output = model.predict(data["text"])
        acc = accuracy_score(data["label"], output)
        macro_f1 = f1_score(data["label"], output, average="macro", zero_division=0)
        macro_prec = precision_score(data["label"], output, average="macro", zero_division=0)
        macro_rec = recall_score(data["label"], output, average="macro", zero_division=0)
        rows.append({
            "model": name,
            "subset": subset,
            "n": len(data),
            "accuracy": round(float(acc), 4),
            "macro_f1": round(float(macro_f1), 4),
            "macro_precision": round(float(macro_prec), 4),
            "macro_recall": round(float(macro_rec), 4),
        })
    return rows


def build_models(config: Dict[str, Any]) -> Dict[str, Any]:
    tfidf_cfg = config["tfidf"]
    seed = config.get("random_seed", 42)
    languages = config.get("languages", ["en", "hi", "te", "de"])

    # Standard word TF-IDF vectorizer
    standard_tfidf = TfidfVectorizer(
        max_features=tfidf_cfg.get("word_max_features", 15000),
        ngram_range=tuple(tfidf_cfg.get("word_ngram_range", [1, 2])),
        min_df=tfidf_cfg.get("min_df", 1),
        sublinear_tf=True,
        tokenizer=tokenize_multilingual,
        token_pattern=None,
    )

    # Hybrid Feature Union (Word TF-IDF + Subword Char TF-IDF + Native Slang features)
    hybrid_union = create_hybrid_feature_union(
        word_max_features=tfidf_cfg.get("word_max_features", 15000),
        char_max_features=tfidf_cfg.get("char_max_features", 25000),
        word_ngram_range=tuple(tfidf_cfg.get("word_ngram_range", [1, 3])),
        char_ngram_range=tuple(tfidf_cfg.get("char_ngram_range", [3, 5])),
        languages=languages,
    )

    return {
        "majority": DummyClassifier(strategy="most_frequent"),
        "standard_tfidf_logistic_regression": Pipeline([
            ("tfidf", standard_tfidf),
            ("model", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed)),
        ]),
        "standard_tfidf_linear_svm": Pipeline([
            ("tfidf", standard_tfidf),
            ("model", CalibratedClassifierCV(LinearSVC(dual="auto", max_iter=10000, tol=1e-3, class_weight="balanced", random_state=seed))),
        ]),
        "hybrid_slang_logistic_regression": Pipeline([
            ("features", hybrid_union),
            ("model", LogisticRegression(max_iter=3000, class_weight="balanced", C=1.5, random_state=seed)),
        ]),
        "hybrid_slang_calibrated_svm": Pipeline([
            ("features", hybrid_union),
            ("model", CalibratedClassifierCV(LinearSVC(dual="auto", max_iter=10000, tol=1e-3, class_weight="balanced", random_state=seed))),
        ]),
        "hybrid_slang_random_forest": Pipeline([
            ("features", hybrid_union),
            ("model", RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=seed)),
        ]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/baseline.json"))
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    train = pd.read_csv(config["train_path"])
    val = pd.read_csv(config["validation_path"])
    test = pd.read_csv(config["test_path"])

    if train["label"].nunique() < 2:
        raise ValueError("Training data needs at least two labels.")

    models = build_models(config)

    Path("models").mkdir(exist_ok=True)
    Path("results/tables").mkdir(parents=True, exist_ok=True)

    val_rows: List[Dict[str, Any]] = []
    test_rows: List[Dict[str, Any]] = []

    print(f"Training {len(models)} models on {len(train)} claims...")
    for name, model in models.items():
        model.fit(train["text"], train["label"])
        model_path = Path("models") / f"{name}.joblib"
        joblib.dump(model, model_path)
        print(f"  -> Trained & saved {name} to {model_path}")

        val_rows.extend(evaluate(name, model, val))
        test_rows.extend(evaluate(name, model, test))

    pd.DataFrame(val_rows).to_csv("results/tables/baseline_validation_metrics.csv", index=False)
    test_df = pd.DataFrame(test_rows)
    test_df.to_csv("results/tables/baseline_test_metrics.csv", index=False)

    print("\n=== EVALUATION RESULTS (OVERALL TEST SET) ===")
    overall_results = test_df[test_df["subset"] == "overall"][["model", "accuracy", "macro_f1", "macro_precision", "macro_recall"]]
    print(overall_results.to_string(index=False))

    print("\nSaved evaluation tables to results/tables/baseline_test_metrics.csv")


if __name__ == "__main__":
    main()
