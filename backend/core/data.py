"""Dataset loading, validation, deterministic splitting and leakage-safe training data."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from .config import Settings
from .errors import DataValidationError
from .schema import CATEGORICAL, FEATURES, NUMERIC, TARGET

VAL_SIZE = 0.20
TEST_SIZE = 0.20


def load_dataset(path: Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise DataValidationError(f"Dataset not found: {path}")
    try:
        return pd.read_csv(path)
    except Exception as exc:  # malformed csv
        raise DataValidationError(f"Could not read dataset: {exc}") from exc


def validate_dataframe(df: pd.DataFrame) -> dict:
    """Check columns, target values and missing values. Returns a report; raises on fatal problems."""
    missing_cols = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing_cols:
        raise DataValidationError(f"Dataset is missing columns: {', '.join(missing_cols)}")
    if len(df) < 100:
        raise DataValidationError("Dataset needs at least 100 rows to train and evaluate.")
    target = df[TARGET]
    if target.isna().any():
        raise DataValidationError("Target column 'Attrition' contains missing values.")
    if not set(target.unique()) <= {"Yes", "No", 1, 0}:
        raise DataValidationError("Target column 'Attrition' must contain only Yes/No (or 1/0).")
    if target.nunique() < 2:
        raise DataValidationError("Target column 'Attrition' needs both classes.")
    for col, allowed in CATEGORICAL.items():
        unknown = set(df[col].dropna().unique()) - set(allowed)
        if unknown:
            raise DataValidationError(f"{col} has unknown categories: {sorted(map(str, unknown))}")
    for col in NUMERIC:
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise DataValidationError(f"{col} must be numeric.")
    nulls = {c: int(n) for c, n in df[FEATURES].isna().sum().items() if n}
    return {"rows": int(len(df)), "missing_values": nulls, "duplicate_rows": int(df.duplicated().sum())}


def _normalise(df: pd.DataFrame) -> pd.DataFrame:
    out = df[FEATURES + [TARGET]].copy()
    out[TARGET] = out[TARGET].map({"Yes": 1, "No": 0, 1: 1, 0: 0}).astype(int)
    return out.reset_index(drop=True)


def data_hash(df: pd.DataFrame) -> str:
    return hashlib.sha256(pd.util.hash_pandas_object(df, index=False).values.tobytes()).hexdigest()[:16]


@dataclass
class Splits:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    base_train_rows: int
    feedback_rows: int
    feedback_dropped: int
    validation: dict

    @property
    def holdout_keys(self) -> set:
        return set(map(tuple, pd.concat([self.val, self.test])[FEATURES].itertuples(index=False, name=None)))


def split_base(df: pd.DataFrame, seed: int):
    """Deterministic stratified 60/20/20 split. Val and test never change for a given dataset+seed."""
    df = _normalise(df)
    rest, test = train_test_split(df, test_size=TEST_SIZE, stratify=df[TARGET], random_state=seed)
    train, val = train_test_split(
        rest, test_size=VAL_SIZE / (1 - TEST_SIZE), stratify=rest[TARGET], random_state=seed
    )
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def load_feedback(path: Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        return pd.DataFrame(columns=FEATURES + [TARGET])
    fb = pd.read_csv(path)
    cols = FEATURES + [TARGET]
    return fb[cols] if set(cols) <= set(fb.columns) else pd.DataFrame(columns=cols)


def append_feedback(path: Path, record: dict, outcome: str) -> None:
    path = Path(path)
    row = pd.DataFrame([{**{f: record[f] for f in FEATURES}, TARGET: outcome}])
    row.to_csv(path, mode="a", header=not path.exists(), index=False)


def build_splits(settings: Settings, include_feedback: bool = True) -> Splits:
    """Validation and test come only from the base dataset. Labelled feedback rows can only
    enter the TRAIN set, and any feedback row identical to a validation/test row is dropped."""
    raw = load_dataset(settings.dataset_path)
    report = validate_dataframe(raw)
    train, val, test = split_base(raw, settings.random_seed)
    base_rows = len(train)
    fb_used = fb_dropped = 0
    if include_feedback:
        fb = load_feedback(settings.feedback_path)
        if len(fb):
            fb = _normalise(fb)
            holdout = set(map(tuple, pd.concat([val, test])[FEATURES].itertuples(index=False, name=None)))
            keep = [tuple(r) not in holdout for r in fb[FEATURES].itertuples(index=False, name=None)]
            fb_dropped = int(len(fb) - sum(keep))
            fb = fb[keep]
            fb_used = int(len(fb))
            train = pd.concat([train, fb], ignore_index=True)
    return Splits(train, val, test, base_rows, fb_used, fb_dropped, report)
