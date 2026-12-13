"""Контрольный пример из predictions_validation.csv, NVTK за 31.08.2026."""

import unittest

from app.model import predict_growth

HEADLINES = [
    "Индекс МосБиржи поднялся к 2115 пунктам на сильных финотчетах нескольких компаний",
    "Рынок акций открылся в основную сессию ростом индексов МосБиржи и РТС на 0,8%",
]


class ModelTests(unittest.TestCase):
    def test_tfidf(self) -> None:
        probability = predict_growth(HEADLINES, "tfidf")
        assert probability is not None
        self.assertAlmostEqual(probability, 0.3331764, delta=1e-5)

    def test_laya(self) -> None:
        # Эталонные эмбеддинги рассчитаны на GPU, сервис обрабатывает те же тексты на CPU.
        probability = predict_growth(HEADLINES, "laya")
        assert probability is not None
        self.assertAlmostEqual(probability, 0.8943532, delta=1e-4)


if __name__ == "__main__":
    unittest.main()
