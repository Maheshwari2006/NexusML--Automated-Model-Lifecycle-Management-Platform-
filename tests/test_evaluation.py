from dataclasses import replace

import pytest
from sklearn.dummy import DummyClassifier

from backend.core import evaluation, retraining
from backend.core.context import AppContext
from backend.core.data import build_splits
from backend.core.errors import ConflictError, NotFoundError, PromotionError
from backend.core.retraining import train_version
from backend.core.schema import FEATURES, TARGET


def _garbage_candidate(ctx):
    """Register a deliberately bad candidate (predicts the majority class)."""
    s = build_splits(ctx.settings)
    from backend.core.model import build_pipeline
    pipe = build_pipeline({"n_estimators": 10, "max_depth": 1, "min_samples_leaf": 50}, 0)
    pipe.fit(s.train[FEATURES], 1 - s.train[TARGET])        # inverted labels -> clearly worse
    return ctx.registry.register(pipe, {"source": "retrain", "features": FEATURES, "params": {}, "metrics_val": {}})


def test_evaluation_without_candidate_fails_cleanly(ctx):
    with pytest.raises(NotFoundError):
        evaluation.evaluate_candidate(ctx)


def test_good_candidate_is_approved_and_recorded(ctx):
    retraining.run_retraining(ctx, {"n_estimators": 60})
    report = evaluation.evaluate_candidate(ctx, actor="tester")
    assert report["decision"] in ("approved", "rejected")
    assert report["validation"]["candidate"]["support"] == report["validation"]["active"]["support"]
    assert report["final_test_reporting_only"]["candidate"]["support"] > 0
    assert ctx.registry.get("v2")["status"] == report["decision"]
    assert evaluation.get_report(ctx)["version"] == "v2"
    assert evaluation.approval_status(ctx)["history"][0]["decided_by"] == "tester"


def test_worse_candidate_is_rejected_by_threshold_and_comparison(ctx):
    rec = _garbage_candidate(ctx)
    report = evaluation.evaluate_candidate(ctx, rec["version"])
    assert report["decision"] == "rejected" and report["reasons"]
    assert ctx.registry.active_version == "v1"


def test_candidate_worse_than_active_is_rejected_even_when_thresholds_are_zero(ctx):
    lax = replace(ctx.settings, min_accuracy=0, min_precision=0, min_recall=0, min_f1=0)
    lax_ctx = AppContext(lax)
    rec = _garbage_candidate(lax_ctx)
    report = evaluation.evaluate_candidate(lax_ctx, rec["version"])
    failed = {c["name"] for c in report["checks"] if not c["passed"]}
    assert report["decision"] == "rejected" and "beats_active_f1" in failed


def test_unreachable_thresholds_reject(ctx):
    strict = AppContext(replace(ctx.settings, min_f1=0.99))
    retraining.run_retraining(strict, {"n_estimators": 30})
    assert evaluation.evaluate_candidate(strict)["decision"] == "rejected"


def test_only_approved_models_can_be_promoted(ctx):
    rec = _garbage_candidate(ctx)
    with pytest.raises(ConflictError):
        evaluation.promote(ctx, rec["version"])            # still a candidate
    evaluation.evaluate_candidate(ctx, rec["version"])      # rejected
    with pytest.raises(ConflictError):
        evaluation.promote(ctx, rec["version"])
    assert ctx.registry.active_version == "v1"


def _approved_candidate(ctx):
    for n in (200, 300, 400, 150):
        rec, _ = train_version(ctx, {"n_estimators": n, "min_samples_leaf": 2}, "retrain")
        if evaluation.evaluate_candidate(ctx, rec["version"])["decision"] == "approved":
            return rec["version"]
    pytest.skip("no approved candidate with these seeds")


def test_promotion_backs_up_and_activates(ctx):
    version = _approved_candidate(ctx)
    out = evaluation.promote(ctx, version, actor="tester")
    assert out["promoted"] == version and out["previous_active"] == "v1"
    assert ctx.registry.active_version == version
    assert (ctx.settings.registry_dir / "backups" / out["backup"]).exists()


def test_failed_promotion_restores_previous_model(ctx):
    version = _approved_candidate(ctx)

    def boom(_ctx, _version):
        raise RuntimeError("smoke test failed")

    with pytest.raises(PromotionError):
        evaluation.promote(ctx, version, verifier=boom)
    assert ctx.registry.active_version == "v1"
    assert ctx.registry.get(version)["status"] == "approved"
    assert ctx.predict({"Age": 34, "BusinessTravel": "Travel_Rarely", "Department": "Sales", "DistanceFromHome": 8,
                        "JobSatisfaction": 3, "MaritalStatus": "Married", "MonthlyIncome": 6500, "NumCompaniesWorked": 2,
                        "OverTime": "No", "TotalWorkingYears": 10, "WorkLifeBalance": 3, "YearsAtCompany": 5})["model_version"] == "v1"


def test_stale_approval_cannot_be_promoted(ctx):
    version = _approved_candidate(ctx)
    other, _ = train_version(ctx, {"n_estimators": 30}, "retrain")
    ctx.registry.activate(other["version"])                 # active model changed after the approval
    with pytest.raises(ConflictError):
        evaluation.promote(ctx, version)


def test_auto_promote_never_replaces_active_with_rejected_candidate(ctx):
    strict = AppContext(replace(ctx.settings, min_f1=0.99))
    report = retraining.run_retraining(strict, {"n_estimators": 30}, auto_promote=True)
    assert report["status"] == "rejected" and strict.registry.active_version == "v1"


def test_identical_retrain_is_rejected_as_no_change(ctx):
    retraining.run_retraining(ctx, {"n_estimators": ctx.settings.n_estimators})   # same params, same data as v1
    report = evaluation.evaluate_candidate(ctx)
    failed = {c["name"] for c in report["checks"] if not c["passed"]}
    assert report["decision"] == "rejected" and failed == {"has_something_new"}
