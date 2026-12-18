"""Train and activate the initial model if the registry is empty (used by Docker build and first run).

Usage: python scripts/bootstrap.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.core.config import Settings  # noqa: E402
from backend.core.context import AppContext  # noqa: E402

if __name__ == "__main__":
    ctx = AppContext(Settings.from_env())
    rec = ctx.bootstrap()
    if rec:
        m = rec["metrics_val"]
        print(f"Trained and activated {rec['version']}  val accuracy={m['accuracy']} precision={m['precision']} recall={m['recall']} f1={m['f1']}")
    else:
        print(f"Registry already has models; active version is {ctx.registry.active_version}.")
