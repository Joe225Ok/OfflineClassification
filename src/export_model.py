"""Collect the fitted system into one bundle for inference: data/models/deploy_k6_fe_<tag>.joblib.

    python src/export_model.py

Run it after src/run_all.py. It needs the cached data, data/results/selected_features.json and the saved models, and
stops if any is missing: it never selects features or fits a model. It checks that the bundle matches the committed
thresholds and gives the pipeline's answers on every test flow. Then src/infer.py can answer new flows.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from k_plus_1 import deploy  # noqa: E402

if __name__ == "__main__":
    deploy.export()
