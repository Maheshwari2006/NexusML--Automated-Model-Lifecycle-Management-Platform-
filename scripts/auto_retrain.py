"""Automated retraining cycle: train a candidate, evaluate it, promote it only if approved.

Run it from cron / a Render cron job / GitHub Actions:
    python scripts/auto_retrain.py                 # always retrain
    python scripts/auto_retrain.py --only-if-drift # retrain only when drift is detected
    python scripts/auto_retrain.py --no-promote    # stop after the approval decision
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.core.config import Settings  # noqa: E402
from backend.core.context import AppContext  # noqa: E402
from backend.core.retraining import run_retraining  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only-if-drift", action="store_true")
    ap.add_argument("--no-promote", action="store_true")
    a = ap.parse_args()
    ctx = AppContext(Settings.from_env())
    ctx.bootstrap()
    result = run_retraining(ctx, only_if_drift=a.only_if_drift, auto_evaluate=True, auto_promote=not a.no_promote, actor="auto_retrain")
    summary = {k: result.get(k) for k in ("status", "reason", "candidate_version", "active_version")}
    if "evaluation" in result:
        summary["decision"] = result["evaluation"]["decision"]
        summary["reasons"] = result["evaluation"]["reasons"]
    print(json.dumps(summary, indent=2))
