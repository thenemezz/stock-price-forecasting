"""Fit both headline classifiers from section 13 of ML.ipynb on the CPU."""

import json
import tarfile
from io import BytesIO

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def train() -> None:
    with tarfile.open("checkpoint3-laya-repro.tar.gz") as archive:
        settings = archive.extractfile("selection_frozen.json")
        sessions = archive.extractfile("sessions.jsonl")
        vectors = archive.extractfile("laya_embeddings.npz")
        if settings is None or sessions is None or vectors is None:
            raise ValueError("Missing checkpoint 3 data")
        config = json.load(settings)
        rows = [json.loads(line) for line in sessions]
        with np.load(BytesIO(vectors.read()), allow_pickle=False) as data:
            for key in ("ticker", "date", "split"):
                if not np.array_equal(data[key], [row[key] for row in rows]):
                    raise ValueError(f"Laya embedding mismatch for {key}")
            embeddings = data["embeddings"]

    mask = np.array([row["split"] == "train" for row in rows])
    training = [row for row in rows if row["split"] == "train"]
    if len(training) != config["split_ranges_counts"]["train"][2]:
        raise ValueError("Unexpected training split size")

    labels = [row["target"] for row in training]
    params = config["tfidf"]
    params["dtype"] = np.dtype(params["dtype"]).type
    params["ngram_range"] = tuple(params["ngram_range"])
    vectorizer = TfidfVectorizer(**params)
    features = vectorizer.fit_transform([row["news_titles"] for row in training])
    classifier = LogisticRegression(C=config["selected_C"]["tfidf_lr"], **config["linear_head"])
    classifier.fit(features, labels)
    joblib.dump((vectorizer, classifier), "tfidf.joblib")

    laya = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=config["selected_C"]["laya_lr"], **config["linear_head"]),
    )
    laya.fit(embeddings[mask], labels)
    joblib.dump(laya, "laya.joblib")
    print(f"Trained TF-IDF and Laya classifiers on {len(training)} sessions")


if __name__ == "__main__":
    train()
