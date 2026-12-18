import pandas as pd
import pytest

from backend.core import monitoring
from backend.core.errors import ConflictError, NotFoundError, ValidationFailure
from backend.core.schema import FEATURES
from tests.conftest import GOOD_RECORD


def _record(row):
    return {k: (v.item() if hasattr(v, "item") else v) for k, v in row[FEATURES].items()}


def test_prediction_is_logged_and_counted(ctx):
    out = ctx.predict(GOOD_RECORD)
    assert out["prediction_id"] == 1 and out["model_version"] == "v1"
    ctx.predict(GOOD_RECORD)
    s = ctx.monitoring_summary()
    assert s["total_predictions"] == 2 and s["predictions_by_version"] == {"v1": 2} and s["active_version"] == "v1"
    assert ctx.log.get(1)["inputs"]["Age"] == 34


def test_invalid_input_is_rejected_and_not_logged(ctx):
    with pytest.raises(ValidationFailure):
        ctx.predict({**GOOD_RECORD, "Age": 3})
    assert ctx.log.count() == 0


def test_drift_needs_enough_data(ctx):
    for _ in range(5):
        ctx.predict(GOOD_RECORD)
    d = ctx.drift()
    assert d["status"] == "insufficient_data" and d["samples"] == 5


def test_no_drift_on_in_distribution_traffic(ctx, dataset):
    for _, row in dataset.sample(300, random_state=3).iterrows():
        ctx.predict(_record(row))
    d = ctx.drift()
    assert d["status"] in ("stable", "warning") and not d["drifted_features"]


def test_drift_detected_on_shifted_traffic(ctx, dataset):
    for _, row in dataset.sample(250, random_state=3).iterrows():
        rec = _record(row)
        rec.update({"OverTime": "Yes", "MonthlyIncome": max(1000, int(rec["MonthlyIncome"] * 0.4))})
        ctx.predict(rec)
    d = ctx.drift()
    assert d["status"] == "drift_detected"
    assert {"OverTime", "MonthlyIncome"} <= set(d["drifted_features"])


def test_psi_is_zero_for_identical_distributions_and_positive_otherwise():
    assert monitoring.psi([0.5, 0.5], [0.5, 0.5]) == pytest.approx(0, abs=1e-9)
    assert monitoring.psi([0.5, 0.5], [0.9, 0.1]) > 0.25


def test_report_is_written_and_contains_real_numbers(ctx):
    ctx.predict(GOOD_RECORD)
    report, path = ctx.monitoring_report()
    assert path.exists() and path.parent == ctx.settings.reports_dir
    assert report["activity"]["total_predictions"] == 1 and report["active_model"]["version"] == "v1"


def test_feedback_is_stored_once(ctx):
    pid = ctx.predict(GOOD_RECORD)["prediction_id"]
    ctx.record_feedback(pid, "No")
    assert ctx.settings.feedback_path.exists()
    with pytest.raises(ConflictError):
        ctx.record_feedback(pid, "Yes")
    with pytest.raises(NotFoundError):
        ctx.record_feedback(999, "Yes")
