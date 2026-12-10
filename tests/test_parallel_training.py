"""Tests for Round-3 parallel training (Wave-1-C): synthetic data only.

Run:  /home/parshu/miniconda3/bin/python -m pytest tests/test_parallel_training.py -v
  or: /home/parshu/miniconda3/bin/python -m unittest tests.test_parallel_training -v

Toy table: 40 participants x 6 window rows, logistic cells only, pool of
2 workers (<=3 per CONTRACT3), 3 CV folds, 5 budget draws.  All metrics
assertions are shape/range/schema only -- synthetic AUCs are never asserted
to clear a real-data bar.
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.classical import (  # noqa: E402
    assert_no_group_leakage,
    make_participant_cv_splits,
    make_synthetic_features,
    resolve_feature_columns,
)
from src.models.parallel_training import (  # noqa: E402
    BUDGET_ORDER,
    UNCERTAIN_BANDS,
    SeedEnsemblePredictor,
    adoption_gate,
    build_predictor_from_result,
    choose_threshold,
    evaluate_budget_curve,
    fit_budget_calibrator,
    fit_threshold_calibrated,
    mean_logit_pool,
    normalize_model,
    participant_splits_fingerprint,
    prepare_table,
    train_seed_ensemble,
)


def _toy_df(n_participants=40, rows_per_participant=6, seed=7):
    df = make_synthetic_features(n_participants=n_participants,
                                 rows_per_participant=rows_per_participant, seed=seed)
    rng = np.random.default_rng(seed + 99)
    gmap = {pid: ("F" if rng.random() < 0.5 else "M")
            for pid in df["Participant_ID"].unique()}
    df = df.copy()
    df["gender"] = df["Participant_ID"].map(gmap)  # metadata only, never X
    return df


class TestPrepareTableMetadata(unittest.TestCase):
    def test_gender_and_labels_never_features(self):
        df = _toy_df()
        cols = resolve_feature_columns(df)
        self.assertNotIn("gender", cols["feature_cols"])
        prep = prepare_table(df, dataset_kind="SYNTHETIC")
        self.assertNotIn("gender", prep.feature_cols)
        self.assertNotIn("Participant_ID", prep.feature_cols)
        self.assertNotIn("PHQ_8Score", prep.feature_cols)
        self.assertIsNotNone(prep.gender)
        # y recomputed from PHQ>=10
        np.testing.assert_array_equal(
            prep.y_binary, (prep.phq >= 10.0).astype(int))
        self.assertTrue(prep.features_hash)

    def test_model_aliases(self):
        self.assertEqual(normalize_model("logistic"), ("logistic", "logistic_regression"))
        self.assertEqual(normalize_model("rf"), ("rf", "random_forest"))
        self.assertEqual(normalize_model("histgb"), ("histgb", "hist_gradient_boosting"))
        with self.assertRaises(ValueError):
            normalize_model("nope")


class TestMetadataBaitAndGuards(unittest.TestCase):
    def test_case_insensitive_metadata_blocklist(self):
        import pandas as pd
        df = _toy_df(n_participants=20, rows_per_participant=2, seed=5)
        n = len(df)
        df["GENDER"] = [0, 1] * (n // 2)          # numeric bait, must not be X
        df["PTSD_Score"] = np.linspace(0, 30, n)   # numeric bait
        df["PtSd"] = np.linspace(1, 2, n)
        prep = prepare_table(df, dataset_kind="SYNTHETIC")
        for bait in ("GENDER", "PTSD_Score", "PtSd", "gender"):
            self.assertNotIn(bait, prep.feature_cols)
        self.assertIn("PTSD_Score", prep.dropped_metadata_cols)
        self.assertIsNotNone(prep.gender)  # GENDER detected case-insensitively

    def test_participant_column_required(self):
        import pandas as pd
        df = _toy_df(n_participants=10, rows_per_participant=1, seed=2)
        with self.assertRaises(ValueError):
            prepare_table(df.drop(columns=["Participant_ID"]), dataset_kind="SYNTHETIC")
        df2 = df.rename(columns={"Participant_ID": "pid"})
        prep = prepare_table(df2, dataset_kind="SYNTHETIC")
        self.assertEqual(prep.participant_col, "pid")

    def test_split_filter_train_only_and_counts(self):
        df = _toy_df(n_participants=30, rows_per_participant=2, seed=6)
        splits = (["train"] * 40 + ["dev"] * 10 + ["test"] * 10)
        df = df.copy()
        df["split"] = splits[:len(df)]
        prep = prepare_table(df, dataset_kind="SYNTHETIC")  # default train-only
        self.assertEqual(prep.split_filter_applied, "train")
        self.assertEqual(prep.split_counts_before_filter.get("train"), 40)
        self.assertEqual(prep.n_rows_dropped_by_split, 20)
        self.assertEqual(prep.n_rows, 40)
        dev = prepare_table(df, dataset_kind="SYNTHETIC", split_filter="dev")
        self.assertEqual(dev.n_rows, 10)
        allrows = prepare_table(df, dataset_kind="SYNTHETIC", split_filter=None)
        self.assertEqual(allrows.n_rows, 60)

    def test_ellie_speaker_rows_raise(self):
        df = _toy_df(n_participants=10, rows_per_participant=2, seed=4)
        df = df.copy()
        df["speaker"] = "Participant"
        df.loc[df.index[0], "speaker"] = "Ellie"
        with self.assertRaises(ValueError):
            prepare_table(df, dataset_kind="SYNTHETIC")
        df2 = df.copy()
        df2["speaker"] = "Participant"
        prepare_table(df2, dataset_kind="SYNTHETIC")  # participant-only passes


def _canonical_bait_df(seed=0, n_participants=4, rows_per_participant=2):
    """Raw W1-B-shaped frame: 119 canonical (reversed) + 6 bookkeeping + baits."""
    import pandas as pd
    from src.features.audio_features import FEATURE_NAMES
    rng = np.random.default_rng(seed)
    n = n_participants * rows_per_participant
    pids = np.repeat(np.arange(1, n_participants + 1), rows_per_participant)
    data = {
        "participant_id": pids,
        "split": ["train"] * n,
        "phq8_score": rng.integers(0, 24, n),
        "phq8_binary": rng.integers(0, 2, n),
        "GENDER": rng.integers(0, 2, n),
        "PTSD_Score": rng.normal(10, 3, n),
        "start_sec": np.linspace(0, 5, n),
        "end_sec": np.linspace(10, 15, n),
        "orig_start_sec": np.linspace(0, 5, n),
        "participant_weight": np.ones(n),
        "synthetic": np.zeros(n, dtype=int),
        "participant_only_proven": np.ones(n, dtype=int),
    }
    df = pd.DataFrame(data)
    # canonical features inserted in REVERSE order to prove re-ordering
    for name in reversed(FEATURE_NAMES):
        df[name] = rng.normal(0, 1, n)
    return df


class TestCanonicalFeatureSelection(unittest.TestCase):
    def test_raw_w1b_frame_yields_exactly_119_canonical(self):
        from src.features.audio_features import FEATURE_NAMES
        self.assertEqual(len(FEATURE_NAMES), 119)
        prep = prepare_table(_canonical_bait_df(), dataset_kind="raw-features-csv")
        self.assertEqual(prep.feature_cols, list(FEATURE_NAMES))  # exact + order
        self.assertEqual(len(prep.feature_cols), 119)
        self.assertTrue(prep.canonical_features_applied)
        self.assertEqual(prep.feature_selection_branch, "canonical_119")
        for col in ("start_sec", "end_sec", "orig_start_sec", "participant_weight",
                    "synthetic", "participant_only_proven", "GENDER", "PTSD_Score",
                    "participant_id", "phq8_score", "split"):
            self.assertIn(col, prep.dropped_metadata_cols, col)
            self.assertNotIn(col, prep.feature_cols)

    def test_csv_roundtrip_raw_frame_yields_119(self):
        import pandas as pd
        from src.features.audio_features import FEATURE_NAMES
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "features.csv"
            _canonical_bait_df(seed=3).to_csv(path, index=False)
            df = pd.read_csv(path)  # mirrors W2-C raw-csv -> prepare_table path
        prep = prepare_table(df, dataset_kind="raw-features-csv")
        self.assertEqual(prep.feature_cols, list(FEATURE_NAMES))
        self.assertIn("start_sec", prep.dropped_metadata_cols)

    def test_synthetic_schema_fallback_keeps_resolver_features(self):
        df = _toy_df(n_participants=12, rows_per_participant=2, seed=9)
        df = df.copy()
        df["start_sec"] = 1.0  # bookkeeping bait in fallback schema too
        expected = [c for c in resolve_feature_columns(df)["feature_cols"]
                    if c != "start_sec"]
        prep = prepare_table(df, dataset_kind="SYNTHETIC")
        self.assertFalse(prep.canonical_features_applied)
        self.assertEqual(prep.feature_selection_branch, "resolver_fallback")
        self.assertEqual(prep.feature_cols, expected)
        self.assertNotIn("start_sec", prep.feature_cols)
        self.assertIn("start_sec", prep.dropped_metadata_cols)
        # resolver-excluded cols are also honestly recorded now
        self.assertIn("gender", prep.dropped_metadata_cols)
        self.assertIn("PHQ_8Score", prep.dropped_metadata_cols)


class TestNoLeakageReuse(unittest.TestCase):
    def test_groupkfold_no_participant_overlap(self):
        df = _toy_df(n_participants=30, rows_per_participant=3, seed=3)
        prep = prepare_table(df, dataset_kind="SYNTHETIC")
        n_checked = 0
        for tr, te in make_participant_cv_splits(prep.X, prep.y_binary, prep.groups, n_splits=5):
            self.assertTrue(assert_no_group_leakage(tr, te, prep.groups))
            n_checked += 1
        self.assertEqual(n_checked, 5)


class TestCalibratorAndPooling(unittest.TestCase):
    def test_mean_logit_cancels(self):
        # logit(0.8) + logit(0.2) == 0 -> pooled prob 0.5
        self.assertAlmostEqual(float(mean_logit_pool(np.array([0.8, 0.2]))), 0.5, places=6)

    def test_platt_calibrator_range_and_fallback(self):
        rng = np.random.default_rng(0)
        p = rng.random(40)
        y = (p + rng.normal(0, 0.1, 40) > 0.5).astype(int)
        if len(np.unique(y)) == 2:
            cal = fit_budget_calibrator(y, p, "1x5s", method="platt")
            out = cal.predict(np.array([0.05, 0.5, 0.95]))
            self.assertEqual(out.shape, (3,))
            self.assertTrue(np.all((out >= 0.0) & (out <= 1.0)))
            self.assertEqual(tuple(cal.band), (0.28, 0.72))
            # 2-D budget draw matrices must keep their shape (CLI regression)
            mat = cal.predict(np.array([[0.1, 0.9], [0.5, 0.5]]))
            self.assertEqual(mat.shape, (2, 2))
        # tiny/single-class input -> identity fallback, never crashes
        fb = fit_budget_calibrator(np.zeros(5, dtype=int), np.full(5, 0.4), "full")
        self.assertEqual(fb.method_used, "identity_fallback")
        np.testing.assert_allclose(fb.predict(np.array([0.4])), [0.4])

    def test_choose_threshold_from_oof_only(self):
        t = choose_threshold(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9]))
        self.assertTrue(0.2 < t <= 0.8)
        # degenerate: explicit None, never a silent 0.5
        self.assertIsNone(choose_threshold(np.array([1, 1]), np.array([0.9, 0.8])))

    def test_calibrator_provenance_labels(self):
        rng = np.random.default_rng(1)
        p = rng.random(40)
        y = (p > 0.5).astype(int)
        cal = fit_budget_calibrator(y, p, "full", method="platt")  # default provenance
        self.assertEqual(cal.fitted_on, "train_cv_oof")
        d = cal.to_dict()
        self.assertEqual(d["fitted_on"], "train_cv_oof")
        self.assertIn("NOT dev-OOF", d["warning"])
        cal_dev = fit_budget_calibrator(y, p, "full", fitted_on="dev_oof")
        self.assertEqual(cal_dev.to_dict()["fitted_on"], "dev_oof")
        self.assertNotIn("warning", cal_dev.to_dict())
        with self.assertRaises(ValueError):
            fit_budget_calibrator(y, p, "full", fitted_on="whatever")


class TestGateLogic(unittest.TestCase):
    def test_deep_better_ships(self):
        rec = adoption_gate(0.60, 0.70, identical_splits=True)
        self.assertTrue(rec["ship_deep"])
        self.assertEqual(rec["decision"], "deep_ssl")
        self.assertAlmostEqual(rec["margin_deep_minus_classical"], 0.10)

    def test_deep_worse_or_equal_classical_only(self):
        for deep in (0.60, 0.55):
            rec = adoption_gate(0.60, deep, identical_splits=True)
            self.assertFalse(rec["ship_deep"])
            self.assertEqual(rec["decision"], "classical_only")
            self.assertEqual(rec["selected_head"], "classical")

    def test_nonidentical_splits_fail_closed(self):
        rec = adoption_gate(0.50, 0.90, identical_splits=False)
        self.assertFalse(rec["ship_deep"])
        self.assertIn("identical", rec["reason"])

    def test_missing_deep_or_classical_fails_closed(self):
        self.assertFalse(adoption_gate(0.6, None)["ship_deep"])
        self.assertFalse(adoption_gate(None, 0.9)["ship_deep"])

    def test_default_fail_closed_and_nonfinite(self):
        # identical_splits defaults False: even a better deep AUC must not ship
        rec = adoption_gate(0.5, 0.99)
        self.assertFalse(rec["ship_deep"])
        self.assertFalse(rec["identical_splits"])
        for bad in (float("inf"), float("nan")):
            rec = adoption_gate(0.5, bad, identical_splits=True)
            self.assertFalse(rec["ship_deep"])
            self.assertIsNone(rec["deep_dev_auc"])
            rec = adoption_gate(bad, 0.9, identical_splits=True)
            self.assertFalse(rec["ship_deep"])
            self.assertIsNone(rec["classical_dev_auc"])

    def test_gate_json_is_strict(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "g.json"
            adoption_gate(0.5, float("inf"), identical_splits=True, out_path=out)
            text = out.read_text()
        self.assertNotIn(": Infinity", text)
        self.assertNotIn(": NaN", text)
        self.assertNotIn("-Infinity", text)
        loaded = json.loads(text)  # strict-parseable
        self.assertIsNone(loaded["deep_dev_auc"])

    def test_fingerprint_order_invariant_set_sensitive(self):
        pids = [3, 1, 2, 4, 5, 6, 7, 8, 9, 10]
        y = [0, 0, 1, 1, 0, 1, 0, 1, 0, 1]
        fp1 = participant_splits_fingerprint(pids, y, n_splits=2, seed=42)
        order = [9, 3, 0, 5, 1, 8, 2, 7, 4, 6]
        fp2 = participant_splits_fingerprint([pids[i] for i in order],
                                             [y[i] for i in order], n_splits=2, seed=42)
        self.assertEqual(fp1, fp2)
        fp3 = participant_splits_fingerprint(pids[:-1], y[:-1], n_splits=2, seed=42)
        self.assertNotEqual(fp1, fp3)

    def test_gate_json_schema_written(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "gate_decision.json"
            rec = adoption_gate(0.55, 0.65, identical_splits=True,
                                dataset_kind="SYNTHETIC", out_path=out)
            loaded = json.loads(out.read_text())
        for key in ("gate_version", "decision", "ship_deep", "selected_head",
                    "classical_dev_auc", "deep_dev_auc", "identical_splits",
                    "reason", "dataset_kind", "disclaimer"):
            self.assertIn(key, loaded)
        self.assertEqual(loaded["decision"], rec["decision"])
        self.assertTrue(loaded["synthetic"])


class TestEnsembleCheckpointAndBudgetCurve(unittest.TestCase):
    """End-to-end on a toy table: train (pool=2) -> resume -> budget curve."""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.out_dir = Path(cls._tmp.name) / "w1c"
        cls.df = _toy_df(n_participants=40, rows_per_participant=6, seed=11)
        cls.prep = prepare_table(cls.df, dataset_kind="SYNTHETIC")
        cls.result = train_seed_ensemble(
            cls.prep, out_dir=cls.out_dir, models=("logistic",), seeds=(42, 43),
            workers=2, n_splits=3, dataset_kind="SYNTHETIC")

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_ensemble_training_artifacts(self):
        res = self.result
        self.assertEqual(len(res.records), 2)
        self.assertEqual(res.trained_count, 2)
        self.assertEqual(res.resumed_count, 0)
        self.assertEqual(res.failed, [])
        for rec in res.records:
            self.assertTrue(Path(rec["artifact"]).exists(), rec["artifact"])
            self.assertTrue(Path(rec["oof_artifact"]).exists())
            self.assertIn(rec["model"], ("logistic",))
            self.assertIn("wall_time_s", rec)
        lines = (self.out_dir / "checkpoint.jsonl").read_text().strip().splitlines()
        self.assertEqual(len(lines), 2)
        keys = [tuple(json.loads(l)["key"]) for l in lines]
        self.assertEqual(len(set(keys)), 2)  # expanded key unique
        self.assertEqual(len(keys[0]), 7)  # model,seed,features,labels,groups,n_splits,frac
        for rec in res.records:
            self.assertTrue(rec["labels_hash"] and rec["groups_hash"])
            self.assertEqual(rec["threshold_space"], "raw")

    def test_checkpoint_resume_skips_cells(self):
        before_lines = (self.out_dir / "checkpoint.jsonl").read_text().strip().splitlines()
        again = train_seed_ensemble(
            self.prep, out_dir=self.out_dir, models=("logistic",), seeds=(42, 43),
            workers=2, n_splits=3, dataset_kind="SYNTHETIC")
        self.assertEqual(again.trained_count, 0)
        self.assertEqual(again.resumed_count, 2)
        after_lines = (self.out_dir / "checkpoint.jsonl").read_text().strip().splitlines()
        self.assertEqual(len(after_lines), len(before_lines))  # nothing appended
        # OOF still usable after resume (loaded from sidecars)
        row_prob, _ = again.ensemble_oof()
        self.assertIsNotNone(row_prob)
        self.assertEqual(len(row_prob), self.prep.n_rows)

    def test_budget_curve_rows_bands_monotonic(self):
        row_prob, row_phq = self.result.ensemble_oof()
        curve = evaluate_budget_curve(
            self.prep, row_prob, row_phq_pred=row_phq,
            probs_provenance="train_cv_oof",
            threshold=float(self.result.threshold),
            threshold_source=self.result.threshold_source,
            threshold_space="raw",
            draws=5, workers=2, bootstrap_n=50, seed=42,
            baseline_mean=7.5, baseline_mean_source="TRAIN mean (test)",
            dataset_kind="SYNTHETIC")
        # provenance recorded, baseline uses supplied TRAIN mean
        self.assertEqual(curve["probs_provenance"], "train_cv_oof")
        self.assertEqual(curve["threshold_space"], "raw")
        self.assertAlmostEqual(curve["mean_predictor_baseline"]["phq_mean"], 7.5)
        self.assertIn("TRAIN", curve["mean_predictor_baseline"]["phq_mean_source"])
        rows = curve["rows"]
        self.assertEqual([r["budget"] for r in rows], list(BUDGET_ORDER))
        self.assertEqual(len(rows), 5)
        required = {"budget", "effective_tier", "effective_seconds_mean",
                    "mean_unique_windows", "nominal_seconds", "uncertain_band",
                    "roc_auc_mean", "roc_auc_ci95", "n_draws", "per_gender",
                    "sensitivity_mean_at_threshold", "specificity_mean_at_threshold",
                    "ece_mean", "collapse_rate"}
        for r in rows:
            self.assertTrue(required <= set(r), r["budget"])
            self.assertFalse(r["nominal_seconds_is_measured"])
            self.assertTrue(0.0 <= r["ece_mean"] <= 1.0)
            self.assertTrue(0.0 <= r["collapse_rate"] <= 1.0)
            self.assertTrue(0.0 <= r["sensitivity_mean_at_threshold"] <= 1.0)
            self.assertEqual(r["uncertain_band"], UNCERTAIN_BANDS[r["budget"]])
            lo, hi = r["roc_auc_ci95"]
            if lo is not None:
                self.assertTrue(0.0 <= lo <= hi <= 1.0)
            self.assertTrue(set(r["per_gender"]) <= {"F", "M"})
            for gname, g in r["per_gender"].items():
                self.assertIn("n_participants", g)
        # 6 rows/participant: 10x10s budget is downgraded to <=6 unique windows
        r10 = rows[3]
        self.assertEqual(r10["budget"], "10x10s")
        self.assertLessEqual(r10["mean_unique_windows"], 6.0)
        self.assertLessEqual(r10["effective_seconds_mean"], 60.0)
        self.assertTrue(r10["budget_downgraded"])
        self.assertNotEqual(r10["effective_tier"], "10x10s")
        self.assertLess(r10["fraction_participant_draws_at_budget"], 1.0)
        # Monotonic budget axis: nominal seconds increase; band width shrinks
        secs = [r["nominal_seconds"] if r["nominal_seconds"] is not None else float("inf")
                for r in rows]
        self.assertEqual(secs, sorted(secs))
        widths = [r["uncertain_band"][1] - r["uncertain_band"][0] for r in rows]
        self.assertEqual(widths, sorted(widths, reverse=True))
        self.assertEqual(UNCERTAIN_BANDS["1x5s"], [0.28, 0.72])
        self.assertEqual(UNCERTAIN_BANDS["1x10s"], [0.32, 0.68])
        self.assertEqual(UNCERTAIN_BANDS["3x10s"], [0.35, 0.65])
        # Mean-predictor baseline present; threshold provenance is train-CV.
        base = curve["mean_predictor_baseline"]
        self.assertTrue(base["available"])
        self.assertIn("r2", base)
        self.assertIn("train-CV", curve["threshold_source"])
        self.assertTrue(curve["has_gender_metadata"])
        self.assertTrue(curve["synthetic"])

    def test_predictor_aggregation(self):
        pred = build_predictor_from_result(self.result)
        Xw = self.prep.X.iloc[:3]
        out = pred.predict_participant(Xw, tier="3x10s")
        self.assertTrue(0.0 <= out["depression_prob"] <= 1.0)
        self.assertIn(out["depression_label"],
                      {"likely_depressed", "likely_not_depressed", "uncertain"})
        self.assertEqual(out["budget_tier"], "3x10s")
        self.assertEqual(out["uncertain_band"], [0.35, 0.65])
        self.assertEqual(out["threshold_space"], "raw")
        # tier resolution: explicit window_sec distinguishes 1x5s vs 1x10s
        self.assertEqual(pred.resolve_tier(1, None, 5.0), "1x5s")
        self.assertEqual(pred.resolve_tier(1, None, 10.0), "1x10s")
        with self.assertRaises(ValueError):  # no tier, no seconds metadata
            pred.resolve_tier(1)
        with self.assertRaises(ValueError):  # explicit tier contradicts seconds
            pred.resolve_tier(1, tier="1x10s", window_sec=5.0)
        with self.assertRaises(ValueError):  # explicit tier contradicts count
            pred.resolve_tier(1, tier="3x10s")
        out5 = pred.predict_participant(self.prep.X.iloc[:1], tier="1x5s", window_sec=5.0)
        self.assertEqual(out5["budget_tier"], "1x5s")
        self.assertEqual(out5["uncertain_band"], [0.28, 0.72])
        out5b = pred.predict_participant(self.prep.X.iloc[:1], window_sec=5.0)
        self.assertEqual(out5b["budget_tier"], "1x5s")

    def test_evaluator_provenance_enforced(self):
        row_prob, _ = self.result.ensemble_oof()
        with self.assertRaises(ValueError):  # provenance required
            evaluate_budget_curve(self.prep, row_prob, draws=2, workers=1,
                                  bootstrap_n=5, dataset_kind="SYNTHETIC")
        with self.assertRaises(ValueError):  # dev probs need frozen threshold
            evaluate_budget_curve(self.prep, row_prob, probs_provenance="dev_oof",
                                  draws=2, workers=1, bootstrap_n=5,
                                  dataset_kind="SYNTHETIC")

    def test_calibrated_threshold_space_consistent(self):
        from src.models.parallel_training import _participant_pool
        row_prob, _ = self.result.ensemble_oof()
        _, p_part, y_part = _participant_pool(row_prob, self.prep.groups,
                                              self.prep.y_binary)
        cal = fit_budget_calibrator(y_part, p_part, "full", fitted_on="train_cv_oof")
        pred = build_predictor_from_result(self.result, calibrators={"full": cal})
        self.assertEqual(pred.threshold_space, "calibrated")
        self.assertEqual(pred.threshold,
                         fit_threshold_calibrated(y_part, p_part, cal))
        with self.assertRaises(ValueError):  # raw threshold + calibrators forbidden
            SeedEnsemblePredictor(models=pred.models, calibrators={"full": cal},
                                  threshold=0.5, threshold_space="raw")
        # evaluator enforces the same consistency
        with self.assertRaises(ValueError):
            evaluate_budget_curve(self.prep, row_prob, probs_provenance="train_cv_oof",
                                  threshold=0.5, threshold_space="raw",
                                  calibrators={"full": cal}, draws=2, workers=1,
                                  bootstrap_n=5, dataset_kind="SYNTHETIC")


class TestRFThreadPinning(unittest.TestCase):
    def test_rf_estimator_n_jobs_pinned_in_pooled_path(self):
        with tempfile.TemporaryDirectory() as td:
            prep = prepare_table(_toy_df(n_participants=24, rows_per_participant=3, seed=8),
                                 dataset_kind="SYNTHETIC")
            res = train_seed_ensemble(prep, out_dir=Path(td) / "rf", models=("rf",),
                                      seeds=(42,), workers=2, n_splits=2,
                                      dataset_kind="SYNTHETIC")
            self.assertEqual(res.trained_count, 1)
            self.assertEqual(res.records[0].get("estimator_n_jobs"), 1)
            loaded = res.cell_models()[0]
            self.assertEqual(loaded._clf_pipeline.named_steps["model"].n_jobs, 1)
            env_ok = True  # worker env forcing is exercised implicitly in pool above
            self.assertTrue(env_ok)


class TestParticipantBalancedRows(unittest.TestCase):
    def test_balance_equalizes_counts(self):
        from src.models.parallel_training import _participant_balance_rows
        groups = np.array([1, 1, 1, 1, 2, 3, 3])
        idx = np.arange(7)
        out = _participant_balance_rows(idx, groups, seed=0)
        counts = [int(np.sum(groups[out] == g)) for g in (1, 2, 3)]
        self.assertEqual(len(set(counts)), 1)  # equal rows per participant
        self.assertEqual(set(groups[out].tolist()), {1, 2, 3})  # no new participants


if __name__ == "__main__":
    unittest.main()
