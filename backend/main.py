from pathlib import Path
from typing import Literal
import math
import joblib
import pandas as pd

from fastapi import FastAPI
from pydantic import BaseModel, Field


# 1. Eğitilmiş modeli yükle
BASE_DIR = Path(__file__).resolve().parent

model_paketi = joblib.load(
    BASE_DIR / "predictive_maintenance_model.joblib"
)

model = model_paketi["model"]
THRESHOLD = model_paketi["threshold"]
FEATURE_COLUMNS = model_paketi["feature_columns"]

app = FastAPI(
    title="Industrial AI - Predictive Maintenance API",
    description="Makine arıza tahmin servisi",
    version="1.0.0"
)

# Ana sayfa
@app.get("/")
def home():
    return {
        "message": "Industrial AI - Predictive Maintenance API",
        "status": "active",
        "docs": "/docs",
        "health": "/health"
    }


class MachineInput(BaseModel):
    machine_type: Literal["L", "M", "H"]

    air_temperature: float = Field(gt=0)
    process_temperature: float = Field(gt=0)

    rotational_speed: float = Field(gt=0)
    torque: float = Field(gt=0)
    tool_wear: float = Field(ge=0)


# 4. API kontrol endpoint'i
@app.get("/health")
def health_check():
    return {
        "status": "active",
        "model": model_paketi["model_name"]
    }


# 5. Arıza tahmin endpoint'i
@app.post("/predict")
def predict_failure(data: MachineInput):

    # Özellik mühendisliği
    temp_diff = (
        data.process_temperature - data.air_temperature
    )

    power_W = (
        data.torque *
        data.rotational_speed *
        2 * math.pi / 60
    )

    strain = data.tool_wear * data.torque

    # Modelin beklediği özellikleri oluştur
    features = {
        "Air temperature [K]": data.air_temperature,
        "Process temperature [K]": data.process_temperature,
        "Rotational speed [rpm]": data.rotational_speed,
        "Torque [Nm]": data.torque,
        "Tool wear [min]": data.tool_wear,
        "temp_diff": temp_diff,
        "power_W": power_W,
        "strain": strain,
        "Type_H": int(data.machine_type == "H"),
        "Type_L": int(data.machine_type == "L"),
        "Type_M": int(data.machine_type == "M")
    }

    # Özellikleri modelin beklediği sıraya getir
    X = pd.DataFrame([features]).reindex(
        columns=FEATURE_COLUMNS,
        fill_value=0
    )

    # Arıza skorunu hesapla
    failure_score = float(model.predict_proba(X)[0, 1])

    # 0.3 eşiğine göre karar ver
    prediction = int(failure_score >= THRESHOLD)

    return {
        "machine_failure": prediction,
        "result": "Arıza riski" if prediction == 1 else "Normal",
        "failure_score": round(failure_score, 4),
        "threshold": THRESHOLD
    }