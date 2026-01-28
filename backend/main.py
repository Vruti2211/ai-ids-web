import logging
import os

os.makedirs("logs", exist_ok=True)

logging.basicConfig(
    filename="logs/predictions.log",
    level=logging.INFO,
    format="%(asctime)s - %(message)s"
)

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import numpy as np
import joblib
import json
import pandas as pd
from tensorflow.keras.models import load_model
from pathlib import Path

# --------------------
# App
# --------------------
app = FastAPI(title="AI-Powered Network Threat Detection API", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --------------------
# Paths
# --------------------
MODELS_DIR = Path("models")
XGB_PATH = MODELS_DIR / "xgb_model.pkl"
LSTM_PATH = MODELS_DIR / "lstm_model.h5"
SCALER_PATH = MODELS_DIR / "lstm_scaler.pkl"
FEATURES_PATH = MODELS_DIR / "feature_columns.json"

# --------------------
# Load models ONCE
# --------------------
try:
    xgb_model = joblib.load(XGB_PATH)
except Exception as e:
    raise RuntimeError(f"Failed to load XGBoost model at {XGB_PATH}: {e}")

lstm_model = None
lstm_scaler = None

if LSTM_PATH.exists():
    try:
        lstm_model = load_model(LSTM_PATH)
    except Exception as e:
        raise RuntimeError(f"Failed to load LSTM model at {LSTM_PATH}: {e}")

if SCALER_PATH.exists():
    try:
        lstm_scaler = joblib.load(SCALER_PATH)
    except Exception as e:
        raise RuntimeError(f"Failed to load LSTM scaler at {SCALER_PATH}: {e}")

# Feature columns (used for validation)
FEATURE_COLUMNS = None
EXPECTED_FEATURES = None

if FEATURES_PATH.exists():
    with open(FEATURES_PATH, "r", encoding="utf-8") as f:
        FEATURE_COLUMNS = json.load(f)
    EXPECTED_FEATURES = len(FEATURE_COLUMNS)
else:
    # fallback if feature_columns.json doesn't exist
    EXPECTED_FEATURES = 36


# --------------------
# Schema
# --------------------
class PredictRequest(BaseModel):
    features: list


# --------------------
# Helpers
# --------------------
def clean_features(raw_features, expected_len: int):
    """
    Convert input list into float list, enforce length.
    Handles numbers and numeric strings safely.
    """
    # Convert using pandas (handles "1", "2.3", " 4 " etc.)
    series = pd.Series(raw_features)
    series = pd.to_numeric(series, errors="coerce").fillna(0.0)
    clean = series.astype(float).tolist()

    if len(clean) != expected_len:
        raise HTTPException(
            status_code=400,
            detail=f"Wrong number of features. You sent {len(clean)} but expected {expected_len}."
        )
    return clean


def scaler_expected_features():
    """
    scikit-learn StandardScaler stores n_features_in_ after fit (newer versions).
    """
    if lstm_scaler is None:
        return None
    return getattr(lstm_scaler, "n_features_in_", None)


# --------------------
# Routes
# --------------------
@app.get("/")
def root():
    return {"message": "AI IDS Backend is running"}


@app.get("/health")
def health():
    return {"status": "OK"}


@app.get("/model-info")
def model_info():
    return {
        "xgb_loaded": True,
        "lstm_loaded": lstm_model is not None,
        "scaler_loaded": lstm_scaler is not None,
        "expected_features": EXPECTED_FEATURES,
        "scaler_expected_features": scaler_expected_features(),
        "feature_columns_file": str(FEATURES_PATH) if FEATURES_PATH.exists() else None,
    }


@app.get("/sample")
def sample():
    """
    Returns a sample payload with the correct feature count.
    Use this in Swagger or your React UI to test.
    """
    # simple zeros sample (safe, always correct length)
    return {"features": [0.0] * EXPECTED_FEATURES, "feature_count": EXPECTED_FEATURES}


@app.post("/predict/xgb")
def predict_xgb(req: PredictRequest):
    try:
        features = clean_features(req.features, EXPECTED_FEATURES)
        X = np.array(features, dtype=np.float32).reshape(1, -1)
        pred = int(xgb_model.predict(X)[0])
        return {"model": "XGBoost", "prediction": pred}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"XGBoost prediction error: {str(e)}")
logging.info(f"XGB prediction={int(prediction)} input={features}")


@app.post("/predict/lstm")
def predict_lstm(req: PredictRequest):
    if lstm_model is None or lstm_scaler is None:
        raise HTTPException(status_code=500, detail="LSTM model/scaler not loaded. Train LSTM first.")

    try:
        features = clean_features(req.features, EXPECTED_FEATURES)
        X = np.array(features, dtype=np.float32).reshape(1, -1)

        # Important: scaler might expect different number (your earlier 33 vs 36 issue)
        n_scaler = scaler_expected_features()
        if n_scaler is not None and n_scaler != X.shape[1]:
            raise HTTPException(
                status_code=500,
                detail=f"LSTM scaler expects {n_scaler} features but API received {X.shape[1]}. "
                       f"Fix by retraining LSTM + scaler using the same 36 features used for XGBoost."
            )

        X_scaled = lstm_scaler.transform(X)
        X_lstm = X_scaled.reshape((1, 1, X_scaled.shape[1]))

        prob = float(lstm_model.predict(X_lstm, verbose=0)[0][0])
        pred = int(prob >= 0.5)

        return {"model": "LSTM", "prediction": pred, "probability": prob}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"LSTM prediction error: {str(e)}")
logging.info(f"LSTM prediction={pred} prob={prob:.6f} input={clean}")


@app.post("/predict/both")
def predict_both(req: PredictRequest):
    """
    Returns both predictions together for UI comparison.
    """
    # reuse both endpoints logic
    xgb = predict_xgb(req)
    lstm = predict_lstm(req)

    return {"xgb": {"prediction": xgb["prediction"]},
            "lstm": {"prediction": lstm["prediction"], "probability": lstm.get("probability")}}
