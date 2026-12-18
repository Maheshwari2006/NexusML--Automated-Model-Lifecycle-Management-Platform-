"""Candidate training. Retraining never changes which model is active unless auto_promote is set
AND the candidate passes evaluation (see evaluation.py)."""
from __future__ import annotations

from datetime import datetime, timezone

from . import tracking
from .data import build_splits, data_hash, load_dataset
from .errors import ConflictError
from .io import write_json
from .model import METRIC_NAMES, evaluate, reference_profile, sanitize_params, train
from .schema import FEATURES


def train_version(ctx, params: dict | None, source: str, with_test: bool = False, status: str = "candidate"):
    """Train on the train split (+ labelled feedback), score on validation, register the version.
    The final test set is only scored for the initial baseline (reporting) - never for selection."""
    s = ctx.settings
    p = sanitize_params(params, ctx.default_params())
    splits = build_splits(s)
    pipe = train(splits.train, p, s.random_seed)
    metrics_val = evaluate(pipe, splits.val)
    meta = {
        "source": source,
        "params": p,
        "features": FEATURES,
        "metrics_val": metrics_val,
        "trained_rows": int(len(splits.train)),
        "base_train_rows": splits.base_train_rows,
        "feedback_rows": splits.feedback_rows,
        "feedback_dropped_as_duplicates_of_holdout": splits.feedback_dropped,
        "dataset_hash": data_hash(load_dataset(s.dataset_path)),
        "parent": ctx.registry.active_version,
    }
    if with_test:
        meta["metrics_test"] = evaluate(pipe, splits.test)
    record = ctx.registry.register(pipe, meta, reference_profile(splits.train, s.random_seed), status=status)
    tracking.log_run(s.experiments_path, f"{source}-{record['version']}", p, {f"val_{k}": v for k, v in metrics_val.items()},
                     {"version": record["version"], "source": source})
    return record, splits


def run_retraining(ctx, params: dict | None = None, only_if_drift: bool = False,
                   auto_evaluate: bool = False, auto_promote: bool = False, actor: str = "system") -> dict:
    from . import evaluation  # local import avoids a cycle

    with ctx.lock:
        active_version = ctx.registry.active_version
        if active_version is None:
            raise ConflictError("No active model to compare against. Run the bootstrap first.")
        if only_if_drift:
            drift = ctx.drift()
            if drift["status"] != "drift_detected":
                return {"status": "skipped", "reason": f"Drift status is '{drift['status']}', so no retraining was needed.",
                        "drift_status": drift["status"]}
        record, splits = train_version(ctx, params, source="retrain")
        active_val = evaluate(ctx.registry.load_model(active_version), splits.val)
        cand_val = record["metrics_val"]
        report = {
            "status": "candidate_created",
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "triggered_by": actor,
            "candidate_version": record["version"],
            "active_version": active_version,
            "params": record["params"],
            "data": {"base_train_rows": splits.base_train_rows, "feedback_rows_added": splits.feedback_rows,
                     "feedback_rows_dropped": splits.feedback_dropped, "validation_rows": int(len(splits.val)),
                     "test_rows_untouched": int(len(splits.test))},
            "validation_comparison": {
                "candidate": cand_val,
                "active": active_val,
                "delta": {m: round(cand_val[m] - active_val[m], 4) for m in METRIC_NAMES},
            },
            "test_set_used_for_training_or_selection": False,
            "note": "The candidate is not active. Run evaluation to approve or reject it.",
        }
        write_json(ctx.settings.retraining_dir / f"retrain-{record['version']}.json", report)
        ctx.registry.update(record["version"], event="retrained", detail=f"candidate trained against {active_version}", actor=actor)
        if auto_evaluate or auto_promote:
            report["evaluation"] = evaluation.evaluate_candidate(ctx, record["version"], actor=actor)
            if auto_promote and report["evaluation"]["decision"] == "approved":
                report["promotion"] = evaluation.promote(ctx, record["version"], actor=actor, reason="auto-promoted after approval")
                report["status"] = "promoted"
            elif auto_promote:
                report["status"] = "rejected"
            else:
                report["status"] = report["evaluation"]["decision"]
        return report


def latest_report(ctx) -> dict | None:
    from .io import read_json

    files = sorted(ctx.settings.retraining_dir.glob("retrain-v*.json"), key=lambda p: int(p.stem.split("-v")[1]))
    return read_json(files[-1]) if files else None
