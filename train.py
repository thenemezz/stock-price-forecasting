"""Reproduce the CPU headline baseline from section 13 of ML.ipynb."""

import json
import tarfile

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


def train() -> None:
    with tarfile.open("checkpoint3-laya-repro.tar.gz") as archive:
        settings = archive.extractfile("selection_frozen.json")
        sessions = archive.extractfile("sessions.jsonl")
        if settings is None or sessions is None:
            raise ValueError("Missing checkpoint 3 data")
        config = json.load(settings)
        rows = [json.loads(line) for line in sessions]

    training = [row for row in rows if row["split"] == "train"]
    if len(training) != config["split_ranges_counts"]["train"][2]:
        raise ValueError("Unexpected training split size")

    params = config["tfidf"]
    params["dtype"] = np.dtype(params["dtype"]).type
    params["ngram_range"] = tuple(params["ngram_range"])
    vectorizer = TfidfVectorizer(**params)
    features = vectorizer.fit_transform([row["news_titles"] for row in training])
    classifier = LogisticRegression(C=config["selected_C"]["tfidf_lr"], **config["linear_head"])
    classifier.fit(features, [row["target"] for row in training])
    joblib.dump((vectorizer, classifier), "model.joblib")
    print(f"Trained TF-IDF + Logistic Regression on {len(training)} sessions")


if __name__ == "__main__":
    train()
