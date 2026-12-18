"""Random Forest pipeline: build, train, evaluate, predict, and reference profile for drift."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .errors import ValidationFailure
from .schema import CATEGORICAL, FEATURES, NUMERIC, TARGET

DECISION_THRESHOLD = 0.5
METRIC_NAMES = ("accuracy", "precision", "recall", "f1")


def sanitize_params(params: dict | None, defaults: dict) -> dict:
    """Merge user-supplied hyper-parameters over defaults and bound them."""
    p = {**defaults, **{k: v for k, v in (params or {}).items() if v is not None or k == "max_depth"}}
    unknown = set(p) - {"n_estimators", "max_depth", "min_samples_leaf"}
    if unknown:
        raise ValidationFailure(f"Unknown hyper-parameters: {', '.join(sorted(unknown))}")
    try:
        n = int(p["n_estimators"])
        leaf = int(p["min_samples_leaf"])
        depth = None if p.get("max_depth") in (None, 0) else int(p["max_depth"])
    except (TypeError, ValueError):
        raise ValidationFailure("Hyper-parameters must be integers.") from None
    if not 10 <= n <= 1000:
        raise ValidationFailure("n_estimators must be between 10 and 1000.")
    if not 1 <= leaf <= 50:
        raise ValidationFailure("min_samples_leaf must be between 1 and 50.")
    if depth is not None and not 1 <= depth <= 50:
        raise ValidationFailure("max_depth must be between 1 and 50.")
    return {"n_estimators": n, "max_depth": depth, "min_samples_leaf": leaf}


def build_pipeline(params: dict, seed: int) -> Pipeline:
    pre = ColumnTransformer(
        [
            ("num", SimpleImputer(strategy="median"), NUMERIC),
            (
                "cat",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(categories=[CATEGORICAL[c] for c in CATEGORICAL], handle_unknown="ignore")),
                    ]
                ),
                list(CATEGORICAL),
            ),
        ]
    )
    rf = RandomForestClassifier(
        n_estimators=params["n_estimators"],
        max_depth=params["max_depth"],
        min_samples_leaf=params["min_samples_leaf"],
        class_weight="balanced_subsample",
        random_state=seed,
        n_jobs=1,
    )
    return Pipeline([("pre", pre), ("rf", rf)])


def train(df: pd.DataFrame, params: dict, seed: int) -> Pipeline:
    pipe = build_pipeline(params, seed)
    pipe.fit(df[FEATURES], df[TARGET])
    return pipe


def predict_proba(pipe: Pipeline, frame: pd.DataFrame) -> np.ndarray:
    return pipe.predict_proba(frame[FEATURES])[:, 1]


def evaluate(pipe: Pipeline, df: pd.DataFrame) -> dict:
    """Metrics for the positive class (employee leaves) at the fixed decision threshold."""
    y = df[TARGET].to_numpy()
    proba = predict_proba(pipe, df)
    pred = (proba >= DECISION_THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    auc = float(roc_auc_score(y, proba)) if len(set(y)) == 2 else None
    return {
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "precision": round(float(precision_score(y, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y, pred, zero_division=0)), 4),
        "roc_auc": None if auc is None else round(auc, 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "support": int(len(y)),
        "positives": int(y.sum()),
    }


def risk_level(p: float) -> str:
    return "high" if p >= 0.6 else "medium" if p >= 0.3 else "low"


def predict_one(pipe: Pipeline, record: dict) -> dict:
    p = float(predict_proba(pipe, pd.DataFrame([record]))[0])
    return {
        "prediction": "Yes" if p >= DECISION_THRESHOLD else "No",
        "attrition_probability": round(p, 4),
        "risk_level": risk_level(p),
    }


def reference_profile(train_df: pd.DataFrame, seed: int, sample_size: int = 500) -> dict:
    """Training-time distribution summary stored beside each model version; drift compares live inputs to it."""
    rng = np.random.default_rng(seed)
    profile: dict = {"rows": int(len(train_df)), "numeric": {}, "categorical": {}}
    for col in NUMERIC:
        values = train_df[col].dropna().to_numpy(dtype=float)
        edges = np.unique(np.quantile(values, np.linspace(0.2, 0.8, 4)))
        counts = np.histogram(values, bins=np.concatenate([[-np.inf], edges, [np.inf]]))[0]
        sample = rng.choice(values, size=min(sample_size, len(values)), replace=False)
        profile["numeric"][col] = {
            "edges": [float(e) for e in edges],
            "proportions": [float(c) / len(values) for c in counts],
            "sample": [float(s) for s in sample],
            "mean": float(values.mean()),
        }
    for col, cats in CATEGORICAL.items():
        counts = train_df[col].value_counts()
        total = max(int(counts.sum()), 1)
        profile["categorical"][col] = {c: float(counts.get(c, 0)) / total for c in cats}
    return profile
