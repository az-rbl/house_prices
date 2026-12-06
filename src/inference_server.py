"""FastAPI inference service for the house purchase binary classifier."""

from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import joblib  # noqa: E402
import keras  # noqa: E402
import pandas as pd  # noqa: E402
from fastapi import FastAPI, Header, HTTPException, status  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402


class PredictionInput(BaseModel):
    """Input payload matching the 23 user-supplied features."""

    country: str = Field(..., min_length=1)
    city: str = Field(..., min_length=1)
    property_type: str = Field(..., min_length=1)
    furnishing_status: str = Field(..., min_length=1)
    property_size_sqft: float
    price: float
    constructed_year: float
    previous_owners: float
    rooms: float
    bathrooms: float
    garage: float
    garden: float
    crime_cases_reported: float
    legal_cases_on_property: float
    customer_salary: float
    loan_amount: float
    loan_tenure_years: float
    monthly_expenses: float
    down_payment: float
    emi_to_income_ratio: float
    satisfaction_score: float
    neighbourhood_rating: float
    connectivity_score: float


class PredictionResponse(BaseModel):
    """Prediction response payload."""

    decision: Literal[0, 1]
    prediction: Literal["BUY", "NO BUY"]
    probability: float
    threshold: float


class _ModelState:
    preprocessor = None
    model = None
    threshold: float = 0.5
    expected_cols: list[str] = []


state = _ModelState()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Load preprocessor, Keras model, and optimal threshold once at startup."""
    root_dir = Path(__file__).resolve().parent.parent
    data_dir = Path(os.environ.get("DATA_DIR", root_dir / "data"))
    model_dir = Path(os.environ.get("MODEL_DIR", root_dir / "models"))

    state.preprocessor = joblib.load(data_dir / "preprocessor.joblib")
    state.model = keras.models.load_model(model_dir / "best_model.keras")
    state.expected_cols = list(state.preprocessor.feature_names_in_)

    params_path = model_dir / "best_params.json"
    if params_path.exists():
        with params_path.open("r", encoding="utf-8") as f:
            params_data = json.load(f)
        state.threshold = float(
            params_data.get("test_metrics", {}).get("optimal_threshold", 0.5)
        )

    yield


app = FastAPI(
    title="House Purchase Inference Service",
    version="1.0.0",
    lifespan=lifespan,
)


def _verify_api_key(x_api_key: str | None) -> None:
    expected_key = os.environ.get("INFERENCE_API_KEY")
    if expected_key and x_api_key != expected_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key",
        )


@app.get("/health")
def health() -> dict[str, object]:
    """Readiness/liveness probe for Azure Container Apps / App Service."""
    ready = state.model is not None and state.preprocessor is not None
    if not ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded",
        )
    return {
        "status": "ok",
        "threshold": state.threshold,
        "feature_count": len(state.expected_cols),
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(
    payload: PredictionInput,
    x_api_key: str | None = Header(default=None),
) -> PredictionResponse:
    """Run preprocessing and Keras inference for a single property."""
    _verify_api_key(x_api_key)

    if state.model is None or state.preprocessor is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded",
        )

    data = payload.model_dump()
    row = {col: data.get(col, 0) for col in state.expected_cols}
    df = pd.DataFrame([row], columns=state.expected_cols)
    X = state.preprocessor.transform(df)
    prob = float(state.model.predict(X, verbose=0).flatten()[0])
    decision: Literal[0, 1] = 1 if prob >= state.threshold else 0

    return PredictionResponse(
        decision=decision,
        prediction="BUY" if decision == 1 else "NO BUY",
        probability=prob,
        threshold=state.threshold,
    )
