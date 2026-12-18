import pandas as pd
import pytest

from backend.core import data
from backend.core.errors import DataValidationError, ValidationFailure
from backend.core.schema import FEATURES, validate_record
from tests.conftest import GOOD_RECORD


def test_dataset_validates(dataset):
    report = data.validate_dataframe(dataset)
    assert report["rows"] == len(dataset)


def test_missing_column_is_rejected(dataset):
    with pytest.raises(DataValidationError):
        data.validate_dataframe(dataset.drop(columns=["OverTime"]))


def test_bad_target_is_rejected(dataset):
    bad = dataset.copy()
    bad.loc[0, "Attrition"] = "Maybe"
    with pytest.raises(DataValidationError):
        data.validate_dataframe(bad)


def test_missing_feature_values_are_reported_not_fatal(dataset):
    df = dataset.copy()
    df.loc[:4, "MonthlyIncome"] = None
    assert data.validate_dataframe(df)["missing_values"]["MonthlyIncome"] == 5


def test_splits_are_disjoint_deterministic_and_sized(dataset):
    a = data.split_base(dataset, 42)
    b = data.split_base(dataset, 42)
    assert all(x.equals(y) for x, y in zip(a, b))
    train, val, test = a
    assert len(train) + len(val) + len(test) == len(dataset)
    assert abs(len(test) / len(dataset) - 0.2) < 0.01 and abs(len(val) / len(dataset) - 0.2) < 0.01


def test_feedback_never_leaks_into_validation_or_test(settings, ctx):
    base = data.build_splits(settings, include_feedback=False)
    holdout_row = base.val.iloc[0]
    record = {f: (holdout_row[f].item() if hasattr(holdout_row[f], "item") else holdout_row[f]) for f in FEATURES}
    data.append_feedback(settings.feedback_path, record, "Yes")   # identical to a validation row
    data.append_feedback(settings.feedback_path, {**GOOD_RECORD, "Age": 61, "TotalWorkingYears": 30, "YearsAtCompany": 12}, "No")
    s = data.build_splits(settings)
    assert s.feedback_dropped == 1 and s.feedback_rows == 1
    assert s.val.equals(base.val) and s.test.equals(base.test)
    assert len(s.train) == len(base.train) + 1
    added = s.train.iloc[len(base.train):].iloc[0]
    assert tuple(added[FEATURES]) != tuple(holdout_row[FEATURES])


def test_validate_record_accepts_good_and_rejects_bad():
    assert validate_record(GOOD_RECORD)["Age"] == 34
    for bad in ({**GOOD_RECORD, "Age": 5}, {**GOOD_RECORD, "OverTime": "Maybe"}, {**GOOD_RECORD, "YearsAtCompany": 20},
                {**GOOD_RECORD, "MonthlyIncome": "lots"}, {k: v for k, v in GOOD_RECORD.items() if k != "Age"}):
        with pytest.raises(ValidationFailure):
            validate_record(bad)
