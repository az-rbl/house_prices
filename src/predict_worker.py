"""Persistent JSON-lines inference worker for the house purchase classifier."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import joblib  # noqa: E402
import keras  # noqa: E402
import pandas as pd  # noqa: E402


def main() -> None:
    root_dir = Path(__file__).resolve().parent.parent
    preprocessor = joblib.load(root_dir / "data" / "preprocessor.joblib")
    model = keras.models.load_model(root_dir / "models" / "best_model.keras")

    threshold = 0.5
    params_path = root_dir / "models" / "best_params.json"
    if params_path.exists():
        with params_path.open("r", encoding="utf-8") as f:
            params_data = json.load(f)
        threshold = float(params_data.get("test_metrics", {}).get("optimal_threshold", 0.5))

    expected_cols = list(preprocessor.feature_names_in_)

    sys.stdout.write(json.dumps({"ready": True, "threshold": threshold}) + "\n")
    sys.stdout.flush()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
            row = {col: payload.get(col, 0) for col in expected_cols}
            df = pd.DataFrame([row], columns=expected_cols)
            X = preprocessor.transform(df)
            prob = float(model.predict(X, verbose=0).flatten()[0])
            decision = 1 if prob >= threshold else 0
            response = {
                "decision": decision,
                "prediction": "BUY" if decision == 1 else "NO BUY",
                "probability": prob,
                "threshold": threshold,
            }
        except Exception as exc:  # noqa: BLE001
            response = {"error": str(exc)}

        sys.stdout.write(json.dumps(response) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
