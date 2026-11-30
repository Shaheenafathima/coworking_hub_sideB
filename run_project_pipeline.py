"""
CREATIVE CO-WORKING HUB: COMPLETE ML & ANALYTICS PIPELINE RUNNER
================================================================
This script acts as the master controller for all models in the project:
  - Model 1: Customer Segmentation (K-Means Clustering + PCA)
  - Model 2: Membership Recommendation System (Multi-class Classifiers)
  - Model 3: Booking Cancellation Prediction (Random Forest / HistGradientBoosting)
  - Model 4: Workspace Utilization, Facility Demand & Cost Analysis (Modules A-E + ML)

Run:
  python run_project_pipeline.py
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

MODELS = {
    "1": ("Model 1: Customer Segmentation", "model1_customer_segmentation.py"),
    "2": ("Model 2: Membership Recommendation", "model2_membership_recommendation.py"),
    "3": ("Model 3: Booking Cancellation Prediction", "model3_booking_cancellation.py"),
    "4": ("Model 4: Workspace & Facility Analytics (Modules A-E)", "model4_facility_workspace_analytics.py"),
    "4a": ("Model 4A: Workspace Utilization ML Regressor", "model4a_workspace_utilization_ml.py"),
}


def run_model(key: str) -> bool:
    name, script = MODELS[key]
    script_path = BASE_DIR / script
    if not script_path.exists():
        print(f"[ERROR] Script not found: {script_path}")
        return False

    print("\n" + "=" * 70)
    print(f"RUNNING {name.upper()}")
    print(f"Script: {script}")
    print("=" * 70)

    try:
        res = subprocess.run(
            [sys.executable, str(script_path)],
            cwd=str(BASE_DIR),
            input="4\nEXIT\n",
            text=True,
            check=True
        )
        return res.returncode == 0
    except subprocess.CalledProcessError as e:
        print(f"[ERROR] Failed running {name}: {e}")
        return False
    except Exception as e:
        print(f"[ERROR] Unexpected error running {name}: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description="Co-Working Hub Master Project Pipeline")
    parser.add_argument(
        "--model",
        choices=["1", "2", "3", "4", "4a", "all"],
        default="all",
        help="Specify which model to run (default: all)"
    )
    args = parser.parse_args()

    print("=" * 70)
    print("CO-WORKING HUB ANALYTICS & MACHINE LEARNING PROJECT PIPELINE")
    print("=" * 70)
    print("Available Models:")
    for k, (name, script) in MODELS.items():
        print(f"  [{k}] {name} ({script})")
    print("  [all] Run All Models sequentially")

    selected = args.model
    if selected == "all":
        successes = []
        for k in ["1", "2", "3", "4", "4a"]:
            ok = run_model(k)
            successes.append((MODELS[k][0], ok))

        print("\n" + "=" * 70)
        print("PIPELINE EXECUTION SUMMARY")
        print("=" * 70)
        for name, ok in successes:
            status = "SUCCESS" if ok else "FAILED"
            print(f"  * {name:<55}: [{status}]")
    else:
        run_model(selected)


if __name__ == "__main__":
    main()
