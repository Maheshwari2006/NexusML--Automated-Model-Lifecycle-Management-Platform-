from dataclasses import replace

import pandas as pd
import pytest

from backend.core.config import Settings
from backend.core.context import AppContext

ADMIN_KEY = "test-admin-key"

GOOD_RECORD = {
    "Age": 34, "BusinessTravel": "Travel_Rarely", "Department": "Research & Development", "DistanceFromHome": 8,
    "JobSatisfaction": 3, "MaritalStatus": "Married", "MonthlyIncome": 6500, "NumCompaniesWorked": 2,
    "OverTime": "No", "TotalWorkingYears": 10, "WorkLifeBalance": 3, "YearsAtCompany": 5,
}


@pytest.fixture
def settings(tmp_path):
    return replace(Settings.from_env(), home=tmp_path / "runtime", admin_api_key=ADMIN_KEY, n_estimators=40,
                   drift_min_samples=100)


@pytest.fixture
def ctx(settings):
    c = AppContext(settings)
    c.bootstrap()
    return c


@pytest.fixture
def dataset(settings):
    return pd.read_csv(settings.dataset_path)
