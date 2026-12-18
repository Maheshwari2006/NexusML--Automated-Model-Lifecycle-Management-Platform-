import pandas as pd
import pytest

from backend.core import data, model
from backend.core.errors import ValidationFailure
from backend.core.schema import FEATURES
from tests.conftest import GOOD_RECORD


def test_training_and_metrics(settings, dataset):
    train, val, _ = data.split_base(dataset, settings.random_seed)
    pipe = model.train(train, model.sanitize_params(None, {"n_estimators": 30, "max_depth": None, "min_samples_leaf": 2}), 1)
    m = model.evaluate(pipe, val)
    for k in ("accuracy", "precision", "recall", "f1", "roc_auc", "confusion_matrix"):
        assert k in m
    cm = m["confusion_matrix"]
    assert cm["tn"] + cm["fp"] + cm["fn"] + cm["tp"] == len(val) == m["support"]
    assert 0 <= m["f1"] <= 1 and m["accuracy"] > 0.6


def test_prediction_matches_pipeline_and_is_consistent(settings, dataset):
    train, _, _ = data.split_base(dataset, settings.random_seed)
    pipe = model.train(train, {"n_estimators": 30, "max_depth": None, "min_samples_leaf": 2}, 1)
    out = model.predict_one(pipe, GOOD_RECORD)
    assert out["prediction"] in ("Yes", "No") and 0 <= out["attrition_probability"] <= 1
    assert out["prediction"] == ("Yes" if out["attrition_probability"] >= 0.5 else "No")
    again = model.predict_one(pipe, GOOD_RECORD)
    assert again == out


def test_unseen_category_does_not_crash(settings, dataset):
    train, _, _ = data.split_base(dataset, settings.random_seed)
    pipe = model.train(train, {"n_estimators": 20, "max_depth": None, "min_samples_leaf": 2}, 1)
    frame = pd.DataFrame([{**GOOD_RECORD, "Department": "Legal"}])
    assert 0 <= model.predict_proba(pipe, frame)[0] <= 1


def test_hyperparameters_are_bounded():
    d = {"n_estimators": 50, "max_depth": None, "min_samples_leaf": 2}
    for bad in ({"n_estimators": 5}, {"n_estimators": 5000}, {"min_samples_leaf": 0}, {"max_depth": 500}, {"bogus": 1}):
        with pytest.raises(ValidationFailure):
            model.sanitize_params(bad, d)


def test_reference_profile_covers_all_features(dataset):
    train, _, _ = data.split_base(dataset, 42)
    prof = model.reference_profile(train, 42)
    assert set(prof["numeric"]) | set(prof["categorical"]) == set(FEATURES)
    for col, p in prof["numeric"].items():
        assert abs(sum(p["proportions"]) - 1) < 1e-9
