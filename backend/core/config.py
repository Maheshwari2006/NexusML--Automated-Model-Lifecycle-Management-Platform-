"""Runtime configuration, read from environment variables. No secrets live in code."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
APP_VERSION = "1.0.0"


def _float(name: str, default: float) -> float:
    return float(os.getenv(name, default))


def _int(name: str, default: int) -> int:
    return int(os.getenv(name, default))


@dataclass(frozen=True)
class Settings:
    home: Path                      # where registry, logs and reports are written
    dataset_path: Path
    admin_api_key: str | None = None
    random_seed: int = 42
    # approval thresholds (validation metrics, positive class = leaves)
    min_accuracy: float = 0.70
    min_precision: float = 0.30
    min_recall: float = 0.30
    min_f1: float = 0.35
    primary_metric: str = "f1"
    min_improvement: float = 0.0    # candidate must beat active primary metric by at least this
    max_metric_regression: float = 0.05  # no metric may drop more than this vs active
    # default model hyper-parameters
    n_estimators: int = 300
    max_depth: int | None = None
    min_samples_leaf: int = 2
    # drift
    drift_min_samples: int = 200
    drift_window: int = 1000
    drift_psi_warning: float = 0.10
    drift_psi_alert: float = 0.25
    cors_origins: tuple[str, ...] = ()

    @classmethod
    def from_env(cls) -> "Settings":
        max_depth = os.getenv("RF_MAX_DEPTH")
        origins = tuple(o.strip() for o in os.getenv("CORS_ORIGINS", "").split(",") if o.strip())
        return cls(
            home=Path(os.getenv("NEXUSML_HOME", ROOT / "runtime")),
            dataset_path=Path(os.getenv("DATASET_PATH", ROOT / "data" / "employee_attrition.csv")),
            admin_api_key=os.getenv("ADMIN_API_KEY") or None,
            random_seed=_int("RANDOM_SEED", 42),
            min_accuracy=_float("MIN_ACCURACY", 0.70),
            min_precision=_float("MIN_PRECISION", 0.30),
            min_recall=_float("MIN_RECALL", 0.30),
            min_f1=_float("MIN_F1", 0.35),
            primary_metric=os.getenv("PRIMARY_METRIC", "f1"),
            min_improvement=_float("MIN_IMPROVEMENT", 0.0),
            max_metric_regression=_float("MAX_METRIC_REGRESSION", 0.05),
            n_estimators=_int("RF_N_ESTIMATORS", 300),
            max_depth=int(max_depth) if max_depth else None,
            min_samples_leaf=_int("RF_MIN_SAMPLES_LEAF", 2),
            drift_min_samples=_int("DRIFT_MIN_SAMPLES", 200),
            drift_window=_int("DRIFT_WINDOW", 1000),
            drift_psi_warning=_float("DRIFT_PSI_WARNING", 0.10),
            drift_psi_alert=_float("DRIFT_PSI_ALERT", 0.25),
            cors_origins=origins,
        )

    # derived paths
    @property
    def registry_dir(self) -> Path:
        return self.home / "registry"

    @property
    def db_path(self) -> Path:
        return self.home / "predictions.sqlite3"

    @property
    def reports_dir(self) -> Path:
        return self.home / "reports"

    @property
    def evaluations_dir(self) -> Path:
        return self.home / "evaluations"

    @property
    def retraining_dir(self) -> Path:
        return self.home / "retraining"

    @property
    def feedback_path(self) -> Path:
        return self.home / "feedback.csv"

    @property
    def experiments_path(self) -> Path:
        return self.home / "experiments.jsonl"

    def ensure_dirs(self) -> None:
        for d in (self.home, self.registry_dir, self.reports_dir, self.evaluations_dir, self.retraining_dir):
            d.mkdir(parents=True, exist_ok=True)

    def thresholds(self) -> dict:
        return {
            "min_accuracy": self.min_accuracy,
            "min_precision": self.min_precision,
            "min_recall": self.min_recall,
            "min_f1": self.min_f1,
            "primary_metric": self.primary_metric,
            "min_improvement": self.min_improvement,
            "max_metric_regression": self.max_metric_regression,
        }
