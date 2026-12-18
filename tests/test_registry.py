import pytest

from backend.core.errors import ConflictError, NotFoundError
from backend.core.retraining import train_version


def test_bootstrap_registers_and_activates_v1(ctx):
    assert ctx.registry.active_version == "v1"
    v = ctx.registry.get("v1")
    assert v["status"] == "active" and v["metrics_val"]["f1"] > 0 and v["metrics_test"]["f1"] > 0
    assert (ctx.settings.registry_dir / "versions" / "v1" / "model.joblib").exists()
    assert ctx.bootstrap() is None  # idempotent


def test_register_creates_new_version_without_touching_active(ctx):
    rec, _ = train_version(ctx, {"n_estimators": 30}, "retrain")
    assert rec["version"] == "v2" and rec["status"] == "candidate"
    assert ctx.registry.active_version == "v1"
    assert [v["version"] for v in ctx.registry.list_versions()] == ["v2", "v1"]


def test_activation_archives_previous_and_records_history(ctx):
    rec, _ = train_version(ctx, {"n_estimators": 30}, "retrain")
    ctx.registry.activate(rec["version"], reason="test")
    assert ctx.registry.get("v1")["status"] == "archived"
    assert ctx.registry.active_version == "v2"
    assert [h["version"] for h in ctx.registry.history()["activation_history"]] == ["v1", "v2"]


def test_rollback_restores_previous_and_preserves_artifacts(ctx):
    rec, _ = train_version(ctx, {"n_estimators": 30}, "retrain")
    ctx.registry.activate(rec["version"])
    out = ctx.registry.rollback(reason="bad day")
    assert out["version"] == "v1" and ctx.registry.active_version == "v1"
    assert ctx.registry.get("v2")["status"] == "archived"
    for v in ("v1", "v2"):
        assert (ctx.settings.registry_dir / "versions" / v / "model.joblib").exists()
    assert list(ctx.settings.registry_dir.joinpath("backups").glob("registry-*.json"))


def test_rollback_validation(ctx):
    with pytest.raises(ConflictError):
        ctx.registry.rollback()                       # nothing earlier
    rec, _ = train_version(ctx, {"n_estimators": 30}, "retrain")
    with pytest.raises(ConflictError):
        ctx.registry.rollback("v2")                   # candidate was never active
    with pytest.raises(NotFoundError):
        ctx.registry.rollback("v99")
    with pytest.raises(ConflictError):
        ctx.registry.rollback("v1")                   # already active


def test_backup_and_restore_state(ctx):
    backup = ctx.registry.backup_state()
    rec, _ = train_version(ctx, {"n_estimators": 30}, "retrain")
    ctx.registry.activate(rec["version"])
    ctx.registry.restore_state(backup)
    assert ctx.registry.active_version == "v1"
