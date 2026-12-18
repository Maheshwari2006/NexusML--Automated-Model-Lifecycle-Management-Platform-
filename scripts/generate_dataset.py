"""Generate a synthetic employee-attrition dataset (IBM HR-style columns).

The shipped data/employee_attrition.csv is SYNTHETIC. It exists so the platform
runs end to end out of the box. Replace it with your real dataset (same columns)
and retrain; see README "Using your own data".

Usage:  python scripts/generate_dataset.py [--rows 1470] [--seed 7] [--out data/employee_attrition.csv]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def generate(rows: int = 1470, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    age = np.clip(rng.normal(37, 9, rows), 18, 60).astype(int)
    dept = rng.choice(["Sales", "Research & Development", "Human Resources"], rows, p=[0.31, 0.64, 0.05])
    travel = rng.choice(["Non-Travel", "Travel_Rarely", "Travel_Frequently"], rows, p=[0.10, 0.71, 0.19])
    marital = rng.choice(["Single", "Married", "Divorced"], rows, p=[0.32, 0.46, 0.22])
    total_years = np.clip(((age - 18) * rng.uniform(0.2, 0.95, rows)).astype(int), 0, 40)
    years_company = np.clip((total_years * rng.beta(2, 3, rows)).astype(int), 0, total_years)
    n_companies = np.minimum(np.clip(rng.poisson(2, rows), 0, 9), np.maximum(total_years, 0))
    dept_bonus = np.where(dept == "Sales", 600, np.where(dept == "Human Resources", -300, 0))
    income = np.clip(1800 + 430 * total_years + dept_bonus + rng.lognormal(7.2, 0.6, rows), 1009, 19999).astype(int)
    distance = np.clip(rng.exponential(8, rows).astype(int) + 1, 1, 29)
    job_sat = rng.choice([1, 2, 3, 4], rows, p=[0.20, 0.19, 0.31, 0.30])
    wlb = rng.choice([1, 2, 3, 4], rows, p=[0.05, 0.23, 0.61, 0.11])
    overtime = rng.choice(["No", "Yes"], rows, p=[0.72, 0.28])

    z = (
        -2.15
        + 1.25 * (overtime == "Yes")
        + 0.75 * (travel == "Travel_Frequently")
        + 0.85 * (marital == "Single")
        - 0.035 * (age - 37)
        - 0.00035 * (income - 6500)
        + 0.035 * (distance - 8)
        - 0.35 * (job_sat - 2.5)
        - 0.30 * (wlb - 2.7)
        + 0.12 * (n_companies - 2)
        - 0.05 * (years_company - 5)
    )
    p = 1 / (1 + np.exp(-z))
    attrition = np.where(rng.random(rows) < p, "Yes", "No")

    return pd.DataFrame(
        {
            "Age": age,
            "BusinessTravel": travel,
            "Department": dept,
            "DistanceFromHome": distance,
            "JobSatisfaction": job_sat,
            "MaritalStatus": marital,
            "MonthlyIncome": income,
            "NumCompaniesWorked": n_companies,
            "OverTime": overtime,
            "TotalWorkingYears": total_years,
            "WorkLifeBalance": wlb,
            "YearsAtCompany": years_company,
            "Attrition": attrition,
        }
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=1470)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "data" / "employee_attrition.csv"))
    a = ap.parse_args()
    df = generate(a.rows, a.seed)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f"wrote {len(df)} rows to {a.out}; attrition rate {(df.Attrition == 'Yes').mean():.3f}")


if __name__ == "__main__":
    main()
