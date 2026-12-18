"""Pydantic request models. Bounds mirror backend/core/schema.py (which re-validates server-side)."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class EmployeeInput(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": {
        "Age": 34, "BusinessTravel": "Travel_Rarely", "Department": "Research & Development", "DistanceFromHome": 8,
        "JobSatisfaction": 3, "MaritalStatus": "Married", "MonthlyIncome": 6500, "NumCompaniesWorked": 2,
        "OverTime": "No", "TotalWorkingYears": 10, "WorkLifeBalance": 3, "YearsAtCompany": 5}})

    Age: int = Field(ge=18, le=65)
    BusinessTravel: Literal["Non-Travel", "Travel_Rarely", "Travel_Frequently"]
    Department: Literal["Sales", "Research & Development", "Human Resources"]
    DistanceFromHome: int = Field(ge=1, le=50, description="Commute distance in km")
    JobSatisfaction: int = Field(ge=1, le=4)
    MaritalStatus: Literal["Single", "Married", "Divorced"]
    MonthlyIncome: int = Field(ge=1000, le=30000)
    NumCompaniesWorked: int = Field(ge=0, le=10)
    OverTime: Literal["No", "Yes"]
    TotalWorkingYears: int = Field(ge=0, le=45)
    WorkLifeBalance: int = Field(ge=1, le=4)
    YearsAtCompany: int = Field(ge=0, le=40)

    @model_validator(mode="after")
    def _consistent(self):
        if self.YearsAtCompany > self.TotalWorkingYears:
            raise ValueError("YearsAtCompany cannot exceed TotalWorkingYears")
        if self.TotalWorkingYears > self.Age - 14:
            raise ValueError("TotalWorkingYears is not plausible for this Age")
        return self


class FeedbackInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    prediction_id: int = Field(ge=1)
    actual_attrition: Literal["Yes", "No"]


class RollbackInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    target_version: str | None = Field(default=None, pattern=r"^v\d+$", description="Defaults to the previously active version")
    reason: str = Field(default="", max_length=300)


class PromoteInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: str = Field(pattern=r"^v\d+$")
    reason: str = Field(default="", max_length=300)


class RetrainInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    n_estimators: int | None = Field(default=None, ge=10, le=1000)
    max_depth: int | None = Field(default=None, ge=1, le=50)
    min_samples_leaf: int | None = Field(default=None, ge=1, le=50)
    only_if_drift: bool = False
    auto_evaluate: bool = False
    auto_promote: bool = Field(default=False, description="Promote automatically only if evaluation approves the candidate")


class EvaluationInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: str | None = Field(default=None, pattern=r"^v\d+$", description="Defaults to the latest candidate")
