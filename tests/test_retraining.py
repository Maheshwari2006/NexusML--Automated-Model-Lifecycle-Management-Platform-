import pytest

from backend.core import retraining
from backend.core.errors import ConflictError
from backend.core.model import METRIC_NAMES


def test_retraining_creates_candidate_and_leaves_active_untouched(ctx):
    report = retraining.run_retraining(ctx, {"n_estimators": 30})
    assert report["status"] == "candidate_created" and report["candidate_version"] == "v2"
    assert ctx.registry.active_version == "v1"
    assert ctx.registry.get("v2")["status"] == "candidate"


def test_candidate_and_active_are_compared_on_same_validation_set(ctx):
    report = retraining.run_retraining(ctx, {"n_estimators": 30})
    cmp = report["validation_comparison"]
    assert cmp["candidate"]["support"] == cmp["active"]["support"]
    for m in METRIC_NAMES:
        assert cmp["delta"][m] == pytest.approx(cmp["candidate"][m] - cmp["active"][m], abs=1e-4)


def test_test_set_is_not_used_for_training_or_selection(ctx):
    report = retraining.run_retraining(ctx, {"n_estimators": 30})
    assert report["test_set_used_for_training_or_selection"] is False
    assert "metrics_test" not in ctx.registry.get("v2")      # candidate is not scored on test until evaluation


def test_only_if_drift_skips_when_traffic_is_stable(ctx):
    report = retraining.run_retraining(ctx, only_if_drift=True)
    assert report["status"] == "skipped"
    assert len(ctx.registry.list_versions()) == 1


def test_feedback_rows_are_added_to_training_only(ctx):
    from tests.conftest import GOOD_RECORD
    for age in (50, 51, 52):
        pid = ctx.predict({**GOOD_RECORD, "Age": age, "TotalWorkingYears": 25})["prediction_id"]
        ctx.record_feedback(pid, "Yes")
    report = retraining.run_retraining(ctx, {"n_estimators": 30})
    assert report["data"]["feedback_rows_added"] == 3
    assert report["data"]["validation_rows"] == ctx.registry.get("v1")["metrics_val"]["support"]


def test_latest_report_is_saved(ctx):
    assert retraining.latest_report(ctx) is None
    retraining.run_retraining(ctx, {"n_estimators": 30})
    assert retraining.latest_report(ctx)["candidate_version"] == "v2"


def test_retraining_requires_an_active_model(settings):
    from backend.core.context import AppContext
    empty = AppContext(settings)
    with pytest.raises(ConflictError):
        retraining.run_retraining(empty)
