from functools import cache
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


@cache
def load_model() -> tuple[TfidfVectorizer, LogisticRegression]:
    return joblib.load(Path(__file__).resolve().parents[1] / "model.joblib")


def predict_growth(headlines: list[str]) -> float | None:
    vectorizer, classifier = load_model()
    # Разделитель и классы (-1, +1) совпадают с разделом 13 ML.ipynb.
    features = vectorizer.transform([" \n ".join(headlines)])
    if not features.nnz:
        return None
    return float(classifier.predict_proba(features)[0, 1])
