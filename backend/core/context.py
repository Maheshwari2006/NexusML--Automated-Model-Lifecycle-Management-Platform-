"""AppContext wires settings, registry and prediction log together. The API layer and the
scripts both use it, so everything is testable without a web server."""
from __future__ import annotations

import threading
import time

from . import monitoring
from .config import Settings
from .data import append_feedback
from .errors import ConflictError, ValidationFailure
from .model import predict_one
from .monitoring import PredictionLog
from .registry import ModelRegistry
from .schema import validate_record


class AppContext:
    def __init__(self, settings: Settings):
        settings.ensure_dirs()
        self.settings = settings
        self.registry = ModelRegistry(settings.registry_dir)
        self.log = PredictionLog(settings.db_path)
        self.lock = threading.RLock()  # serialises lifecycle changes (retrain / evaluate / promote / rollback)

    def default_params(self) -> dict:
        s = self.settings
        return {"n_estimators": s.n_estimators, "max_depth": s.max_depth, "min_samples_leaf": s.min_samples_leaf}

    def bootstrap(self) -> dict | None:
        """Train and activate the first model if the registry is empty. Returns the record or None."""
        with self.lock:
            if not self.registry.is_empty():
                return None
            from .retraining import train_version  # local import avoids a cycle

            record, _ = train_version(self, None, source="initial", with_test=True)
            return self.registry.activate(record["version"], reason="initial model", actor="system")

    def active_model(self):
        version = self.registry.active_version
        if version is None:
            raise ConflictError("No active model. Run the bootstrap (python scripts/bootstrap.py).")
        return version, self.registry.load_model(version)

    def predict(self, record: dict) -> dict:
        clean = validate_record(record)
        version, pipe = self.active_model()
        start = time.perf_counter()
        out = predict_one(pipe, clean)
        latency = (time.perf_counter() - start) * 1000
        pid = self.log.log(version, clean, out["prediction"], out["attrition_probability"], latency)
        return {"prediction_id": pid, "model_version": version, **out}

    def record_feedback(self, prediction_id: int, outcome: str) -> dict:
        if outcome not in ("Yes", "No"):
            raise ValidationFailure("actual_attrition must be 'Yes' or 'No'.")
        row = self.log.get(prediction_id)
        if row["feedback"] is not None:
            raise ConflictError(f"Prediction {prediction_id} already has a feedback label.")
        append_feedback(self.settings.feedback_path, row["inputs"], outcome)
        self.log.set_feedback(prediction_id, outcome)
        return {"prediction_id": prediction_id, "actual_attrition": outcome, "used_for": "next retraining run (train split only)"}

    # ---- monitoring ----
    def drift(self) -> dict:
        version = self.registry.active_version
        profile = self.registry.load_profile(version) if version else None
        live = self.log.inputs_frame(self.settings.drift_window)
        result = monitoring.compute_drift(profile, live, self.settings)
        result["model_version"] = version
        return result

    def monitoring_summary(self) -> dict:
        s = self.log.summary()
        active = self.registry.get(self.registry.active_version) if self.registry.active_version else None
        return {**s, "active_version": self.registry.active_version, "drift_status": self.drift()["status"],
                "active_model_created_at": None if not active else active["created_at"]}

    def monitoring_report(self):
        active = self.registry.get(self.registry.active_version) if self.registry.active_version else None
        return monitoring.build_report(self.log.summary(), self.drift(), active, self.log.recent(20), self.settings.reports_dir)
