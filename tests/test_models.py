import unittest

from app.ml.model import ROOT, predict_growth

HEADLINES = [
    "Индекс МосБиржи поднялся к 2115 пунктам на сильных финотчетах нескольких компаний",
    "Рынок акций открылся в основную сессию ростом индексов МосБиржи и РТС на 0,8%",
]


class ModelTests(unittest.TestCase):
    @unittest.skipUnless((ROOT / "tfidf.joblib").exists(), "Run in Docker with trained TF-IDF")
    def test_tfidf(self) -> None:
        probability = predict_growth(HEADLINES, "tfidf")
        assert probability is not None
        self.assertAlmostEqual(probability, 0.3331764, delta=1e-5)

    @unittest.skipUnless((ROOT / "laya.joblib").exists(), "Run in Docker with trained Laya")
    def test_laya(self) -> None:
        probability = predict_growth(HEADLINES, "laya")
        assert probability is not None
        # Для Laya допуск шире из-за различий между расчётами на CPU и эталоном на GPU.
        self.assertAlmostEqual(probability, 0.8943532, delta=1e-4)


if __name__ == "__main__":
    unittest.main()
