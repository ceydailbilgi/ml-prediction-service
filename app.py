import os
from contextlib import asynccontextmanager
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from features import FEATURES

MODEL_PATH = os.getenv("MODEL_PATH", "model.joblib")

# api_field_name -> training column name, e.g. "tenure_in_months" -> "Tenure in Months"
COLUMN_NAMES = {c.lower().replace(" ", "_"): c for c in FEATURES}

YesNo = Literal["Yes", "No"]


class CustomerFeatures(BaseModel):
    """Input schema. Invalid values or ranges are rejected with HTTP 422."""

    age: int = Field(ge=18, le=100)
    number_of_dependents: int = Field(ge=0, le=20)
    number_of_referrals: int = Field(ge=0, le=50)
    tenure_in_months: int = Field(ge=1, le=120)
    avg_monthly_gb_download: float = Field(ge=0, le=500)
    avg_monthly_long_distance_charges: float = Field(ge=0, le=500)
    monthly_charge: float = Field(gt=0, le=1000)
    total_charges: float = Field(ge=0)
    married: YesNo
    offer: Literal["None", "Offer A", "Offer B", "Offer C", "Offer D", "Offer E"]
    phone_service: YesNo
    multiple_lines: YesNo
    internet_type: Literal["None", "DSL", "Cable", "Fiber Optic"]
    online_security: YesNo
    online_backup: YesNo
    device_protection_plan: YesNo
    premium_tech_support: YesNo
    streaming_tv: YesNo
    streaming_movies: YesNo
    streaming_music: YesNo
    unlimited_data: YesNo
    contract: Literal["Month-to-Month", "One Year", "Two Year"]
    paperless_billing: YesNo
    payment_method: Literal["Bank Withdrawal", "Credit Card", "Mailed Check"]

    model_config = {
        "json_schema_extra": {
            "examples": [{
                "age": 45, "number_of_dependents": 0, "number_of_referrals": 1,
                "tenure_in_months": 5, "avg_monthly_gb_download": 20,
                "avg_monthly_long_distance_charges": 12.5, "monthly_charge": 85.5,
                "total_charges": 420.0, "married": "No", "offer": "None",
                "phone_service": "Yes", "multiple_lines": "No", "internet_type": "Fiber Optic",
                "online_security": "No", "online_backup": "No", "device_protection_plan": "No",
                "premium_tech_support": "No", "streaming_tv": "Yes", "streaming_movies": "Yes",
                "streaming_music": "No", "unlimited_data": "Yes", "contract": "Month-to-Month",
                "paperless_billing": "Yes", "payment_method": "Bank Withdrawal",
            }]
        }
    }

    def to_frame(self) -> pd.DataFrame:
        """Convert the API fields to the column names the model was trained on."""
        row = {COLUMN_NAMES[name]: value for name, value in self.model_dump().items()}
        return pd.DataFrame([row])


class PredictionResponse(BaseModel):
    churn_prediction: int = Field(description="1 = likely to churn, 0 = likely to stay")
    churn_probability: float
    risk_level: Literal["low", "medium", "high"]


@asynccontextmanager
async def lifespan(app: FastAPI):
    path = os.getenv("MODEL_PATH", MODEL_PATH)
    app.state.model = joblib.load(path) if os.path.exists(path) else None
    yield


app = FastAPI(title="Telco Churn Prediction API", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": app.state.model is not None}


@app.post("/predict", response_model=PredictionResponse)
def predict(customer: CustomerFeatures):
    model = app.state.model
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Run `python train.py` first.")

    probability = float(model.predict_proba(customer.to_frame())[0][1])
    risk = "high" if probability >= 0.66 else "medium" if probability >= 0.33 else "low"
    return PredictionResponse(
        churn_prediction=int(probability >= 0.5),
        churn_probability=round(probability, 4),
        risk_level=risk,
    )
