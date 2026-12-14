"""Guard test dùng fixture nhỏ, không dự đoán hay đo chỉ số test T10 của project."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from src.data import FEATURES, candidates, fit_text, generate_assets
from src.final_experiment import (code_fingerprints, input_fingerprints, paired_intervals,
                                  run_final_test, sha256, verify_frozen, write_json)
from src.predict import recommend
import pandas as pd


class FrozenTestTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.data, self.out = self.root / "data", self.root / "final"
        self.data.mkdir()
        (self.out / "models").mkdir(parents=True)
        for name in ["tstd.csv", "kho.csv", "gui.csv"]:
            (self.data / name).write_text("toy fixture,not project test\n")
        paths = {"model8": self.out / "models/lambdarank_8.txt",
                 "model7": self.out / "models/lambdarank_7.txt",
                 "vectorizer": self.out / "models/tfidf.joblib"}
        for path in paths.values():
            path.write_text("fixture, never loaded")
        write_json(self.out / "final_protocol.json", {
            "data_sha256": input_fingerprints(self.data), "code_sha256": code_fingerprints(),
            "model_sha256": {name: sha256(path) for name, path in paths.items()}})

    def test_changed_data_rejected(self):
        (self.data / "gui.csv").write_text("changed")
        with self.assertRaisesRegex(ValueError, "Dữ liệu khác"):
            verify_frozen(self.out, self.data)

    def test_changed_model_rejected(self):
        (self.out / "models/lambdarank_8.txt").write_text("changed")
        with self.assertRaisesRegex(ValueError, "Mô hình khác"):
            verify_frozen(self.out, self.data)

    def test_completed_test_only_reads_cache(self):
        result = self.out / "test_results.csv"
        result.write_text("phuong_an,Hit@3\nfixture,50\n")
        write_json(self.out / "test_complete.json", {"result_sha256": {result.name: sha256(result)}})
        with patch("src.final_experiment.lgb.Booster", side_effect=AssertionError("Không được load/predict")):
            cached = run_final_test(self.data, self.out)
        self.assertEqual(cached.iloc[0]["Hit@3"], 50)
        self.assertFalse((self.out / "test_started.json").exists())

    def test_interrupted_test_does_not_restart(self):
        write_json(self.out / "test_started.json", {"fixture": True})
        with self.assertRaisesRegex(RuntimeError, "không chạy lại"):
            run_final_test(self.data, self.out)

    def test_modified_cached_results_rejected(self):
        result = self.out / "test_results.csv"
        result.write_text("a,b\n1,2\n")
        write_json(self.out / "test_complete.json", {"result_sha256": {result.name: sha256(result)}})
        result.write_text("a,b\n9,9\n")
        with self.assertRaisesRegex(ValueError, "Kết quả test đã bị thay đổi"):
            run_final_test(self.data, self.out)


class InferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tstd, cls.kho = generate_assets()
        cls.vec = fit_text(cls.tstd)

    class DummyRanker:
        def predict(self, frame):
            if frame.columns.tolist() != FEATURES:
                raise AssertionError("Sai cột đầu vào")
            return np.arange(len(frame), dtype=float)

    def test_inference_does_not_need_target_price_or_labels(self):
        q = self.tstd.iloc[0].drop(["gia_m2", "tap"])
        result = recommend(q, self.kho, self.DummyRanker(), self.vec)
        self.assertEqual(len(result), 3)
        self.assertEqual(result.ma_kho.nunique(), 3)
        self.assertTrue(set(result.ma_kho).issubset(set(candidates(q, self.kho).ma_kho)))
        self.assertTrue(result.diem_model.is_monotonic_decreasing)

    def test_empty_candidate_schema(self):
        q = self.tstd.iloc[0].copy()
        q["xa"] = "XA_99"
        result = recommend(q, self.kho, self.DummyRanker(), self.vec)
        self.assertEqual(len(result), 0)
        self.assertTrue(set(FEATURES + ["diem_model"]).issubset(result.columns))

    def test_bad_query_rejected(self):
        q = self.tstd.iloc[0].copy()
        q["dien_tich"] = 0
        with self.assertRaisesRegex(ValueError, "dien_tich"):
            recommend(q, self.kho, self.DummyRanker(), self.vec)

    def test_bootstrap_uses_paired_queries(self):
        detail = pd.DataFrame({"phuong_an": ["A", "A", "B", "B"],
                               "so_bc": ["q1", "q2", "q2", "q1"],
                               "hit3": [1., 0., 0., 1.], "ndcg3": [1., 0., 0., 1.]})
        intervals = paired_intervals(detail, [("A", "B")], n_bootstrap=100)
        self.assertTrue(intervals.chenh_lech_A_tru_B.eq(0).all())
        self.assertTrue(intervals.ci95_thap.eq(0).all())
        self.assertTrue(intervals.ci95_cao.eq(0).all())


if __name__ == "__main__":
    unittest.main()
