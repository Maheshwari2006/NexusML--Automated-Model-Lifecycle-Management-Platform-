"""Candidate evaluation, approval decisions and safe promotion.

Decisions use VALIDATION metrics only. The untouched final test set is scored after the decision
and stored for reporting; it never influences approval."""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np

from . import tracking
from .data import build_splits, load_dataset
from .errors import ConflictError, NotFoundError, PromotionError
from .io import read_json, write_json
from .model import METRIC_NAMES, evaluate
from .schema import FEATURES


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def evaluate_candidate(ctx, version: str | None = None, actor: str = "system") -> dict:
    s = ctx.settings
    with ctx.lock:
        if version is None:
            cand = ctx.registry.latest_candidate()
            if cand is None:
                raise NotFoundError("There is no candidate model to evaluate. Run retraining first.")
            version = cand["version"]
        rec = ctx.registry.get(version)
        if rec["status"] not in ("candidate", "approved", "rejected"):
            raise ConflictError(f"{version} is {rec['status']} and cannot be evaluated as a candidate.")
        active_version = ctx.registry.active_version
        splits = build_splits(s)
        cand_model = ctx.registry.load_model(version)
        cand_val = evaluate(cand_model, splits.val)
        active_val = evaluate(ctx.registry.load_model(active_version), splits.val) if active_version else None

        checks = [{"name": "feature_schema", "passed": rec.get("features") == FEATURES,
                   "detail": "Candidate uses the same feature columns as production."}]
        if active_version:
            act = ctx.registry.get(active_version)
            unchanged = rec.get("params") == act.get("params") and rec.get("trained_rows") == act.get("trained_rows") \
                and rec.get("dataset_hash") == act.get("dataset_hash")
            checks.append({"name": "has_something_new", "passed": not unchanged,
                           "detail": "Candidate must differ from the active model in settings or training data "
                                     "(an identical retrain would only churn versions)."})
        for m in METRIC_NAMES:
            need = getattr(s, f"min_{m}")
            checks.append({"name": f"min_{m}", "passed": cand_val[m] >= need, "actual": cand_val[m], "required": need,
                           "detail": f"Validation {m} must be at least {need}."})
        if active_val is not None:
            primary = s.primary_metric
            need = round(active_val[primary] + s.min_improvement, 4)
            checks.append({"name": f"beats_active_{primary}", "passed": cand_val[primary] >= need, "actual": cand_val[primary],
                           "required": need, "detail": f"Validation {primary} must be at least the active model's ({active_val[primary]}) plus {s.min_improvement}."})
            for m in METRIC_NAMES:
                floor = round(active_val[m] - s.max_metric_regression, 4)
                checks.append({"name": f"no_regression_{m}", "passed": cand_val[m] >= floor, "actual": cand_val[m], "required": floor,
                               "detail": f"{m} may not drop more than {s.max_metric_regression} below the active model."})
        failed = [c for c in checks if not c["passed"]]
        decision = "approved" if not failed else "rejected"
        reasons = [f"{c['name']}: {c.get('actual', 'n/a')} < {c.get('required', 'required')}" if "actual" in c else f"{c['name']} failed" for c in failed]

        # Final test set: scored once the decision is made; reporting only.
        cand_test = evaluate(cand_model, splits.test)
        active_test = evaluate(ctx.registry.load_model(active_version), splits.test) if active_version else None

        report = {
            "version": version, "decision": decision, "decided_at": _now(), "decided_by": actor,
            "active_version_at_decision": active_version, "thresholds": s.thresholds(),
            "checks": checks, "reasons": reasons,
            "validation": {"candidate": cand_val, "active": active_val},
            "final_test_reporting_only": {"candidate": cand_test, "active": active_test,
                                          "note": "Not used for the decision."},
        }
        write_json(s.evaluations_dir / f"{version}.json", report)
        ctx.registry.update(version, status=decision, event=decision, actor=actor,
                            detail="; ".join(reasons) or "all checks passed", metrics_val=cand_val, metrics_test=cand_test,
                            decision={"decision": decision, "decided_at": report["decided_at"], "decided_by": actor,
                                      "active_version_at_decision": active_version, "reasons": reasons})
        tracking.log_run(s.experiments_path, f"evaluation-{version}", {"decision": decision}, {f"val_{k}": v for k, v in cand_val.items()},
                         {"version": version, "decision": decision})
        return report


def get_report(ctx, version: str | None = None) -> dict:
    files = sorted(ctx.settings.evaluations_dir.glob("v*.json"), key=lambda p: int(p.stem[1:]))
    if version:
        data = read_json(ctx.settings.evaluations_dir / f"{version}.json")
        if data is None:
            raise NotFoundError(f"No evaluation report exists for {version}.")
        return data
    if not files:
        raise NotFoundError("No evaluation has been run yet.")
    return read_json(files[-1])


def approval_status(ctx) -> dict:
    files = sorted(ctx.settings.evaluations_dir.glob("v*.json"), key=lambda p: int(p.stem[1:]))
    history = []
    for f in files:
        r = read_json(f)
        history.append({"version": r["version"], "decision": r["decision"], "decided_at": r["decided_at"],
                        "decided_by": r["decided_by"], "reasons": r["reasons"]})
    pending = ctx.registry.latest_candidate()
    return {
        "active_version": ctx.registry.active_version,
        "thresholds": ctx.settings.thresholds(),
        "latest_candidate": None if not pending else {"version": pending["version"], "status": pending["status"],
                                                      "metrics_val": pending.get("metrics_val"), "created_at": pending["created_at"]},
        "history": list(reversed(history)),
    }


def verify_model(ctx, version: str) -> None:
    """Post-promotion smoke test: the model must load and produce valid probabilities on real rows."""
    model = ctx.registry.load_model(version)
    sample = load_dataset(ctx.settings.dataset_path).head(5)[FEATURES]
    proba = model.predict_proba(sample)[:, 1]
    if proba.shape[0] != len(sample) or not np.all((proba >= 0) & (proba <= 1)):
        raise RuntimeError("model produced invalid probabilities")


def promote(ctx, version: str, actor: str = "system", reason: str = "", verifier=None) -> dict:
    verifier = verifier or verify_model
    with ctx.lock:
        rec = ctx.registry.get(version)
        if rec["status"] != "approved":
            raise ConflictError(f"{version} is '{rec['status']}'. Only approved models can be promoted.")
        previous = ctx.registry.active_version
        if (rec.get("decision") or {}).get("active_version_at_decision") != previous:
            raise ConflictError(f"The approval for {version} was made against {rec['decision']['active_version_at_decision']}, "
                                f"but {previous} is active now. Re-run evaluation before promoting.")
        backup = ctx.registry.backup_state()
        try:
            ctx.registry.activate(version, reason=reason or "promoted after approval", actor=actor)
            verifier(ctx, version)
        except Exception as exc:
            ctx.registry.restore_state(backup)
            raise PromotionError(f"Promotion of {version} failed ({exc}). The previous model {previous} was restored.") from exc
        return {"promoted": version, "previous_active": previous, "backup": backup.name, "promoted_at": _now(), "actor": actor}
