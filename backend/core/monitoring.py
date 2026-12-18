"""Prediction logging (SQLite), monitoring summary, data-drift detection and reports."""
from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Settings
from .errors import NotFoundError
from .io import write_json
from .schema import CATEGORICAL, FEATURES, NUMERIC

EPS = 1e-4


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class PredictionLog:
    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with self._conn() as c:
            c.execute(
                """CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    inputs TEXT NOT NULL,
                    prediction TEXT NOT NULL,
                    probability REAL NOT NULL,
                    latency_ms REAL NOT NULL,
                    feedback TEXT
                )"""
            )

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        return conn

    def log(self, version: str, inputs: dict, prediction: str, probability: float, latency_ms: float) -> int:
        with self._lock, self._conn() as c:
            cur = c.execute(
                "INSERT INTO predictions (created_at, model_version, inputs, prediction, probability, latency_ms) VALUES (?,?,?,?,?,?)",
                (_now(), version, json.dumps(inputs), prediction, float(probability), float(latency_ms)),
            )
            return int(cur.lastrowid)

    def get(self, prediction_id: int) -> dict:
        with self._conn() as c:
            row = c.execute("SELECT * FROM predictions WHERE id = ?", (prediction_id,)).fetchone()
        if row is None:
            raise NotFoundError(f"Prediction {prediction_id} does not exist.")
        d = dict(row)
        d["inputs"] = json.loads(d["inputs"])
        return d

    def set_feedback(self, prediction_id: int, outcome: str) -> None:
        with self._lock, self._conn() as c:
            c.execute("UPDATE predictions SET feedback = ? WHERE id = ?", (outcome, prediction_id))

    def count(self) -> int:
        with self._conn() as c:
            return int(c.execute("SELECT COUNT(*) FROM predictions").fetchone()[0])

    def recent(self, limit: int = 20) -> list[dict]:
        with self._conn() as c:
            rows = c.execute("SELECT * FROM predictions ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["inputs"] = json.loads(d["inputs"])
            out.append(d)
        return out

    def inputs_frame(self, limit: int) -> pd.DataFrame:
        with self._conn() as c:
            rows = c.execute("SELECT inputs FROM predictions ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        if not rows:
            return pd.DataFrame(columns=FEATURES)
        return pd.DataFrame([json.loads(r["inputs"]) for r in rows])[FEATURES]

    def summary(self) -> dict:
        since = (datetime.now(timezone.utc) - timedelta(hours=24)).isoformat(timespec="seconds")
        with self._conn() as c:
            total = c.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
            last24 = c.execute("SELECT COUNT(*) FROM predictions WHERE created_at >= ?", (since,)).fetchone()[0]
            agg = c.execute(
                "SELECT AVG(probability) p, AVG(latency_ms) l, SUM(prediction='Yes') y, MAX(created_at) last FROM predictions"
            ).fetchone()
            by_version = c.execute("SELECT model_version v, COUNT(*) n FROM predictions GROUP BY model_version").fetchall()
            fb = c.execute("SELECT COUNT(*) FROM predictions WHERE feedback IS NOT NULL").fetchone()[0]
        return {
            "total_predictions": int(total),
            "predictions_last_24h": int(last24),
            "predicted_attrition_rate": round(float(agg["y"] or 0) / total, 4) if total else None,
            "average_probability": round(float(agg["p"]), 4) if total else None,
            "average_latency_ms": round(float(agg["l"]), 2) if total else None,
            "last_prediction_at": agg["last"],
            "predictions_by_version": {r["v"]: int(r["n"]) for r in by_version},
            "feedback_labels": int(fb),
        }


# ---------------- drift ----------------
def psi(expected: list[float], actual: list[float]) -> float:
    e = np.clip(np.asarray(expected, dtype=float), EPS, None)
    a = np.clip(np.asarray(actual, dtype=float), EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def _status(value: float, settings: Settings) -> str:
    if value >= settings.drift_psi_alert:
        return "drift"
    if value >= settings.drift_psi_warning:
        return "warning"
    return "stable"


def compute_drift(profile: dict | None, live: pd.DataFrame, settings: Settings) -> dict:
    n = int(len(live))
    base = {"samples": n, "required_samples": settings.drift_min_samples, "features": []}
    if profile is None:
        return {**base, "status": "unavailable", "message": "The active model has no reference profile."}
    if n < settings.drift_min_samples:
        return {**base, "status": "insufficient_data",
                "message": f"Need at least {settings.drift_min_samples} logged predictions; have {n}."}
    from scipy.stats import ks_2samp  # scipy ships with scikit-learn

    feats = []
    for col in NUMERIC:
        ref = profile["numeric"][col]
        values = pd.to_numeric(live[col], errors="coerce").dropna().to_numpy(dtype=float)
        counts = np.histogram(values, bins=np.concatenate([[-np.inf], ref["edges"], [np.inf]]))[0]
        props = (counts / max(len(values), 1)).tolist()
        score = psi(ref["proportions"], props)
        ks_p = float(ks_2samp(ref["sample"], values).pvalue) if len(values) else None
        feats.append({"feature": col, "type": "numeric", "psi": round(score, 4), "status": _status(score, settings),
                      "ks_p_value": None if ks_p is None else round(ks_p, 6),
                      "reference_mean": round(ref["mean"], 3), "live_mean": round(float(values.mean()), 3) if len(values) else None})
    for col, cats in CATEGORICAL.items():
        ref = profile["categorical"][col]
        counts = live[col].value_counts()
        total = max(int(counts.sum()), 1)
        props = [float(counts.get(c, 0)) / total for c in cats]
        score = psi([ref[c] for c in cats], props)
        feats.append({"feature": col, "type": "categorical", "psi": round(score, 4), "status": _status(score, settings),
                      "reference_share": {c: round(ref[c], 3) for c in cats},
                      "live_share": {c: round(p, 3) for c, p in zip(cats, props)}})
    drifted = [f["feature"] for f in feats if f["status"] == "drift"]
    warned = [f["feature"] for f in feats if f["status"] == "warning"]
    status = "drift_detected" if drifted else "warning" if warned else "stable"
    return {**base, "status": status, "drifted_features": drifted, "warning_features": warned, "features": feats,
            "thresholds": {"warning": settings.drift_psi_warning, "drift": settings.drift_psi_alert}}


def build_report(ctx_summary: dict, drift: dict, active: dict | None, recent: list[dict], reports_dir: Path) -> tuple[dict, Path]:
    now = datetime.now(timezone.utc)
    report = {
        "report_type": "monitoring",
        "generated_at": now.isoformat(timespec="seconds"),
        "active_model": None if not active else {
            "version": active["version"], "status": active["status"], "created_at": active["created_at"],
            "validation_metrics": active.get("metrics_val"), "test_metrics": active.get("metrics_test"),
        },
        "activity": ctx_summary,
        "drift": drift,
        "recent_predictions": [
            {"id": r["id"], "at": r["created_at"], "model": r["model_version"], "prediction": r["prediction"],
             "probability": r["probability"]} for r in recent
        ],
    }
    path = Path(reports_dir) / f"monitoring-{now.strftime('%Y%m%dT%H%M%SZ')}.json"
    write_json(path, report)
    return report, path
