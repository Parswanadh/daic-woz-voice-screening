"""Smoke tests for Agent 3 classical ML (synthetic data only).

Run:  python -m pytest tests/test_classical.py -v
  or: python -m unittest tests.test_classical -v   (from project root)
"""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.classical import (  # noqa: E402
    DISCLAIMER,
    DepressionClassifier,
    SentimentProxyHead,
    assert_no_group_leakage,
    cross_validate_participant,
    encode_binary_labels,
    extract_fallback_features,
    make_participant_cv_splits,
    make_synthetic_features,
    make_synthetic_wav,
    resolve_feature_columns,
)


class TestSyntheticTrainPredict(unittest.TestCase):
    def setUp(self):
        self.df = make_synthetic_features(n_participants=90, seed=7)
        self.cols = resolve_feature_columns(self.df)
        assert self.cols["participant_col"] == "Participant_ID"
        assert self.cols["phq_col"] == "PHQ_8Score"
        assert self.cols["binary_col"] == "depression_label"
        self.X = self.df[self.cols["feature_cols"]]
        self.y = self.df["depression_label"].to_numpy()
        self.phq = self.df["PHQ_8Score"].to_numpy(dtype=float)

    def test_logistic_smoke(self):
        clf = DepressionClassifier(model_type="logistic_regression", task="both")
        clf.fit(self.X, y_binary=self.y, phq_scores=self.phq)
        proba = clf.predict_proba(self.X)
        self.assertEqual(proba.shape, (len(self.X), 2))
        self.assertTrue(np.all((proba >= 0) & (proba <= 1)))
        preds = clf.predict(self.X)
        self.assertTrue(set(np.unique(preds)) <= {0, 1})
        phq_pred = clf.predict_phq8(self.X)
        self.assertTrue(np.all((phq_pred >= 0) & (phq_pred <= 24)))

    def test_random_forest_and_svm_smoke(self):
        for mt in ("random_forest", "svm", "hist_gradient_boosting"):
            clf = DepressionClassifier(model_type=mt, task="classification", random_state=1)
            clf.fit(self.X, y=self.y)
            p = clf.predict_proba_positive(self.X.head(5))
            self.assertEqual(p.shape, (5,))
            self.assertTrue(np.all((p >= 0) & (p <= 1)), mt)

    def test_fit_from_phq_only_derives_binary(self):
        clf = DepressionClassifier(task="both")
        clf.fit(self.X, y=self.phq)  # continuous PHQ -> binary >= 10 + regression
        self.assertIsNotNone(clf._clf_pipeline)
        self.assertIsNotNone(clf._reg_pipeline)

    def test_encode_binary_labels(self):
        out = encode_binary_labels(["likely_depressed", "likely_not_depressed", "depressed"])
        self.assertEqual(out.tolist(), [1, 0, 1])

    def test_feature_importance(self):
        clf = DepressionClassifier(model_type="random_forest", task="classification")
        clf.fit(self.X, y=self.y)
        imp = clf.feature_importance()
        self.assertIn("feature", imp.columns)
        self.assertIn("importance", imp.columns)
        self.assertGreaterEqual(imp["importance"].iloc[0], imp["importance"].iloc[-1])

    def test_save_load_roundtrip(self):
        clf = DepressionClassifier(task="both").fit(self.X, y_binary=self.y, phq_scores=self.phq)
        with tempfile.TemporaryDirectory() as td:
            path = str(Path(td) / "m.joblib")
            clf.save(path)
            loaded = DepressionClassifier.load(path)
            self.assertEqual(loaded.model_name, clf.model_name)
            np.testing.assert_allclose(loaded.predict_proba_positive(self.X.head(3)),
                                       clf.predict_proba_positive(self.X.head(3)))


class TestGroupKFoldNoLeakage(unittest.TestCase):
    def test_no_participant_overlap(self):
        # 30 participants x 3 rows each -> row splits would leak, group must not
        df = make_synthetic_features(n_participants=30, rows_per_participant=3, seed=3)
        cols = resolve_feature_columns(df)
        X = df[cols["feature_cols"]]
        y = df["depression_label"].to_numpy()
        groups = df["Participant_ID"].to_numpy()
        n_checked = 0
        for tr, te in make_participant_cv_splits(X, y, groups, n_splits=5):
            self.assertTrue(assert_no_group_leakage(tr, te, groups))
            n_checked += 1
        self.assertEqual(n_checked, 5)

    def test_leakage_detector_raises_on_bad_split(self):
        groups = np.array([1, 1, 2, 2, 3, 3])
        with self.assertRaises(AssertionError):
            assert_no_group_leakage([0, 1, 2], [2, 3, 4], groups)

    def test_cross_validate_participant(self):
        df = make_synthetic_features(n_participants=60, seed=11)
        cols = resolve_feature_columns(df)
        cv = cross_validate_participant(
            df[cols["feature_cols"]], y_binary=df["depression_label"].to_numpy(),
            phq_scores=df["PHQ_8Score"].to_numpy(dtype=float),
            groups=df["Participant_ID"].to_numpy(), n_splits=5)
        self.assertEqual(cv["n_splits"], 5)
        self.assertIsNotNone(cv["oof_classification"])
        self.assertIsNotNone(cv["oof_regression"])
        self.assertIn("roc_auc", cv["oof_classification"])
        self.assertIn("mae", cv["oof_regression"])


class TestSentimentProxy(unittest.TestCase):
    def test_expressive_vs_flat(self):
        head = SentimentProxyHead()
        hi = head.predict({"rms_energy_mean": 0.30, "f0_variability": 0.25,
                           "speech_rate": 5.0, "pause_ratio": 0.10})
        lo = head.predict({"rms_energy_mean": 0.03, "f0_variability": 0.03,
                           "speech_rate": 1.2, "pause_ratio": 0.65})
        self.assertGreater(hi["arousal"], lo["arousal"])
        self.assertTrue(-1.0 <= hi["valence"] <= 1.0)
        self.assertTrue(0.0 <= lo["arousal"] <= 1.0)
        self.assertEqual(lo["label"], "low_arousal_flat")

    def test_empty_features_are_finite_and_in_range(self):
        out = SentimentProxyHead().predict({})
        self.assertTrue(np.isfinite(out["valence"]) and np.isfinite(out["arousal"]))


class TestPredictAudioContract(unittest.TestCase):
    def setUp(self):
        self.df = make_synthetic_features(n_participants=80, seed=5)
        cols = resolve_feature_columns(self.df)
        self.clf = DepressionClassifier(task="both")
        self.clf.fit(self.df[cols["feature_cols"]],
                     y_binary=self.df["depression_label"].to_numpy(),
                     phq_scores=self.df["PHQ_8Score"].to_numpy(dtype=float))

    def test_fallback_extractor_keys(self):
        with tempfile.TemporaryDirectory() as td:
            wav = make_synthetic_wav(str(Path(td) / "t.wav"), kind="expressive")
            feats = extract_fallback_features(wav)
            for key in ("rms_energy_mean", "f0_mean", "f0_variability",
                        "speech_rate", "pause_ratio", "mfcc1_mean"):
                self.assertIn(key, feats)
            self.assertTrue(all(np.isfinite(v) for v in feats.values()))

    def test_contract_dict(self):
        with tempfile.TemporaryDirectory() as td:
            wav = make_synthetic_wav(str(Path(td) / "t.wav"), kind="flat")
            out = self.clf.predict_audio(wav)
        self.assertEqual(set(out), {"depression_prob", "depression_label",
                                    "phq8_regression", "sentiment", "confidence",
                                    "model_name", "disclaimer"})
        self.assertIsInstance(out["depression_prob"], float)
        self.assertTrue(0.0 <= out["depression_prob"] <= 1.0)
        self.assertIn(out["depression_label"],
                      {"likely_depressed", "likely_not_depressed", "uncertain"})
        self.assertIsInstance(out["phq8_regression"], float)
        self.assertTrue(0.0 <= out["phq8_regression"] <= 24.0)
        self.assertEqual(set(out["sentiment"]), {"valence", "arousal", "label"})
        self.assertTrue(-1.0 <= out["sentiment"]["valence"] <= 1.0)
        self.assertTrue(0.0 <= out["sentiment"]["arousal"] <= 1.0)
        self.assertIsInstance(out["sentiment"]["label"], str)
        self.assertTrue(0.0 <= out["confidence"] <= 1.0)
        self.assertIsInstance(out["model_name"], str)
        self.assertEqual(out["disclaimer"], DISCLAIMER)

    def test_untrained_raises(self):
        with tempfile.TemporaryDirectory() as td:
            wav = make_synthetic_wav(str(Path(td) / "t.wav"))
            with self.assertRaises(RuntimeError):
                DepressionClassifier().predict_audio(wav)


class TestAgent2ColumnsAndRepeatedCV(unittest.TestCase):
    def test_resolve_agent2_column_names(self):
        import pandas as pd
        df = pd.DataFrame({
            "participant_id": [1, 2], "split": ["train", "dev"], "channel": ["P", "P"],
            "phq8_score": [12, 4], "phq8_binary": [0, 0],  # id-409-style error
            "gender": ["F", "M"], "ptsd": [30, 2], "quality_flag": [1, 0],
            "label_source": ["x", "y"],
            "rms_mean": [0.1, 0.2], "f0_mean": [150.0, 190.0],
        })
        cols = resolve_feature_columns(df)
        self.assertEqual(cols["participant_col"], "participant_id")
        self.assertEqual(cols["phq_col"], "phq8_score")
        self.assertEqual(cols["binary_col"], "phq8_binary")
        # gender/split/labels/metadata are NOT features (no gender/Ellie/
        # demographic/quality leakage; X must be canonical acoustic features)
        for meta in ("gender", "ptsd", "quality_flag", "channel", "label_source", "split"):
            self.assertNotIn(meta, cols["feature_cols"])
        self.assertIn("rms_mean", cols["feature_cols"])

    def test_repeated_seeds_and_mean_baseline(self):
        df = make_synthetic_features(n_participants=60, seed=13)
        cols = resolve_feature_columns(df)
        cv = cross_validate_participant(
            df[cols["feature_cols"]], y_binary=df["depression_label"].to_numpy(),
            phq_scores=df["PHQ_8Score"].to_numpy(dtype=float),
            groups=df["Participant_ID"].to_numpy(), n_splits=5, cv_seeds=[42, 43])
        self.assertEqual(cv["cv_seeds"], [42, 43])
        self.assertEqual(len(cv["per_seed"]), 2)
        self.assertEqual(cv["n_splits"], 10)
        self.assertIn("f1_pos", cv["oof_classification"])
        self.assertIn("mae", cv["oof_regression_mean_baseline"])
        self.assertIn("mae", cv["mean_regression_baseline"])

    def test_width_mismatch_raises_instead_of_fabricating(self):
        df = make_synthetic_features(n_participants=40, seed=2)
        cols = resolve_feature_columns(df)
        clf = DepressionClassifier(task="classification")
        clf.fit(df[cols["feature_cols"]], y=df["depression_label"].to_numpy())
        with self.assertRaises(ValueError):
            clf.predict_proba_positive(np.zeros((2, 3)))


class TestAgent2StylePredictAudio(unittest.TestCase):
    def test_agent2_named_features_contract(self):
        import pandas as pd
        rng = np.random.default_rng(0)
        n = 70
        phq = rng.integers(0, 25, n)
        df = pd.DataFrame({
            "participant_id": range(1, n + 1),
            "phq8_score": phq,
            "phq8_binary": (phq >= 10).astype(int),
            "rms_mean": np.clip(0.18 - 0.004 * phq + rng.normal(0, 0.03, n), 0.01, 0.5),
            "rms_std": np.clip(0.06 + rng.normal(0, 0.015, n), 0.005, 0.2),
            "f0_mean": np.clip(175 - 1.5 * phq + rng.normal(0, 15, n), 80, 300),
            "f0_std": np.clip(30 - 0.7 * phq + rng.normal(0, 5, n), 3, 80),
            "pause_ratio": np.clip(0.25 + 0.012 * phq + rng.normal(0, 0.05, n), 0.02, 0.85),
            "words_per_sec": np.clip(2.6 - 0.06 * phq + rng.normal(0, 0.3, n), 0.3, 5),
            "mfcc_mean_0": -100 + rng.normal(0, 10, n),
            "mfcc_std_0": np.clip(8 + rng.normal(0, 2, n), 0.5, 30),
        })
        clf = DepressionClassifier(task="both")
        clf.fit(df.drop(columns=["participant_id", "phq8_score", "phq8_binary"]),
                y_binary=df["phq8_binary"].to_numpy(), phq_scores=phq.astype(float))
        with tempfile.TemporaryDirectory() as td:
            wav = make_synthetic_wav(str(Path(td) / "t.wav"), kind="expressive")
            out = clf.predict_audio(wav)
            # module-level form with an explicit saved model path (Agent5 route)
            from src.models.classical import predict_audio as module_predict_audio
            p = str(Path(td) / "m.joblib")
            clf.save(p)
            out2 = module_predict_audio(wav, model_path=p)
        for o in (out, out2):
            self.assertEqual(set(o["sentiment"]), {"valence", "arousal", "label"})
            self.assertTrue(0.0 <= o["depression_prob"] <= 1.0)
            self.assertEqual(o["disclaimer"], DISCLAIMER)

    def test_sentiment_proxy_agent2_style_dict(self):
        head = SentimentProxyHead()
        hi = head.predict({"rms_mean": 0.30, "f0_mean": 200.0, "f0_std": 45.0,
                           "words_per_sec": 3.0, "pause_ratio": 0.1})
        lo = head.predict({"rms_mean": 0.03, "f0_mean": 120.0, "f0_std": 6.0,
                           "words_per_sec": 0.8, "pause_ratio": 0.65})
        self.assertGreater(hi["arousal"], lo["arousal"])


if __name__ == "__main__":
    unittest.main()
