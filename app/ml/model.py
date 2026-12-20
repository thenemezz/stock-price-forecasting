from functools import cache
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from app.ml.laya import LayaEncoder
from app.schemas import ModelName

ROOT = Path(__file__).resolve().parents[2]


@cache
def load_tfidf() -> tuple[TfidfVectorizer, LogisticRegression]:
    return joblib.load(ROOT / "tfidf.joblib")


@cache
def load_laya() -> tuple[LayaEncoder, Pipeline]:
    return LayaEncoder(ROOT / "laya"), joblib.load(ROOT / "laya.joblib")


def predict_growth(headlines: list[str], model: ModelName) -> float | None:
    # Оба классификатора обучены на классах (-1, +1), столбец 1 соответствует росту.
    if model == "laya":
        encoder, pipeline = load_laya()
        return float(pipeline.predict_proba(encoder.encode(headlines))[0, 1])

    vectorizer, classifier = load_tfidf()
    features = vectorizer.transform([" \n ".join(headlines)])
    if not features.nnz:
        return None
    return float(classifier.predict_proba(features)[0, 1])
