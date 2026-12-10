"""Evaluation + prediction integration (Agent 5 owns this package)."""

from .metrics import (
    LEAKAGE_WARNING,
    TEST_LABEL_NOTE,
    audit_participant_splits,
    calibration_note,
    calibration_summary,
    classification_metrics,
    evaluate_predictions,
    fairness_by_gender,
    leakage_warning,
    mean_predictor_baseline,
    participant_level_splits,
    participant_level_train_test_split,
    regression_metrics,
)
from .predictor import (
    DISCLAIMER,
    extract_simple_features,
    make_synthetic_wav,
    model_availability,
    normalize_prediction,
    predict_audio,
)

__all__ = [
    "LEAKAGE_WARNING",
    "TEST_LABEL_NOTE",
    "audit_participant_splits",
    "calibration_note",
    "calibration_summary",
    "classification_metrics",
    "evaluate_predictions",
    "fairness_by_gender",
    "leakage_warning",
    "mean_predictor_baseline",
    "participant_level_splits",
    "participant_level_train_test_split",
    "regression_metrics",
    "DISCLAIMER",
    "extract_simple_features",
    "make_synthetic_wav",
    "model_availability",
    "normalize_prediction",
    "predict_audio",
]
