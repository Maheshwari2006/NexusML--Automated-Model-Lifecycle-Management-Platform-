"""Experiment tracking. Always appends to a local JSONL log; additionally logs to MLflow when
the optional `mlflow` package is installed (pip install -r requirements-mlflow.txt)."""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

log = logging.getLogger("nexusml.tracking")


def mlflow_available() -> bool:
    try:
        import mlflow  # noqa: F401
        return True
    except Exception:
        return False


def log_run(path: Path, name: str, params: dict, metrics: dict, tags: dict | None = None) -> dict:
    flat = {k: v for k, v in metrics.items() if isinstance(v, (int, float)) and v is not None}
    entry = {
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "name": name,
        "params": params,
        "metrics": flat,
        "tags": tags or {},
        "mlflow": False,
    }
    if mlflow_available():
        try:
            import mlflow

            mlflow.set_tracking_uri((Path(path).parent / "mlruns").as_uri())
            mlflow.set_experiment("nexusml-attrition")
            with mlflow.start_run(run_name=name):
                mlflow.log_params({k: str(v) for k, v in params.items()})
                mlflow.log_metrics(flat)
                mlflow.set_tags({k: str(v) for k, v in (tags or {}).items()})
            entry["mlflow"] = True
        except Exception as exc:  # tracking must never break the lifecycle
            log.warning("MLflow logging failed: %s", exc)
    try:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
    except OSError as exc:
        log.warning("Could not write experiment log: %s", exc)
    return entry
