"""Single source of truth for the feature schema (used by training, prediction, drift)."""
from __future__ import annotations

from .errors import ValidationFailure

TARGET = "Attrition"

NUMERIC = [
    "Age", "DistanceFromHome", "JobSatisfaction", "MonthlyIncome",
    "NumCompaniesWorked", "TotalWorkingYears", "WorkLifeBalance", "YearsAtCompany",
]
CATEGORICAL = {
    "BusinessTravel": ["Non-Travel", "Travel_Rarely", "Travel_Frequently"],
    "Department": ["Sales", "Research & Development", "Human Resources"],
    "MaritalStatus": ["Single", "Married", "Divorced"],
    "OverTime": ["No", "Yes"],
}
FEATURES = NUMERIC + list(CATEGORICAL)

# inclusive (min, max) bounds for numeric inputs at prediction time
RANGES = {
    "Age": (18, 65),
    "DistanceFromHome": (1, 50),
    "JobSatisfaction": (1, 4),
    "MonthlyIncome": (1000, 30000),
    "NumCompaniesWorked": (0, 10),
    "TotalWorkingYears": (0, 45),
    "WorkLifeBalance": (1, 4),
    "YearsAtCompany": (0, 40),
}


def validate_record(record: dict) -> dict:
    """Validate one prediction input; return a clean dict containing exactly FEATURES."""
    if not isinstance(record, dict):
        raise ValidationFailure("Input must be an object of feature values.")
    missing = [f for f in FEATURES if f not in record or record[f] is None]
    if missing:
        raise ValidationFailure(f"Missing required fields: {', '.join(missing)}")
    clean: dict = {}
    for col in NUMERIC:
        try:
            value = float(record[col])
        except (TypeError, ValueError):
            raise ValidationFailure(f"{col} must be a number.") from None
        lo, hi = RANGES[col]
        if value != value or not (lo <= value <= hi):  # NaN-safe
            raise ValidationFailure(f"{col} must be between {lo} and {hi}.")
        clean[col] = int(value) if float(value).is_integer() else value
    for col, allowed in CATEGORICAL.items():
        if record[col] not in allowed:
            raise ValidationFailure(f"{col} must be one of: {', '.join(allowed)}.")
        clean[col] = record[col]
    if clean["YearsAtCompany"] > clean["TotalWorkingYears"]:
        raise ValidationFailure("YearsAtCompany cannot exceed TotalWorkingYears.")
    if clean["TotalWorkingYears"] > clean["Age"] - 14:
        raise ValidationFailure("TotalWorkingYears is not plausible for this Age.")
    return clean
