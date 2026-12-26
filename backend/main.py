
from pathlib import Path
from typing import Literal
import math
import joblib
import pandas as pd

from backend.database import get_connection
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

# http://127.0.0.1:8000/docs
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

# 2. Ana sayfa
@app.get("/")
def home():
    return {
        "message": "Industrial AI - Predictive Maintenance API",
        "status": "active",
        "docs": "/docs",
        "health": "/health"
    }


# 3. API giriş modeli
class MachineInput(BaseModel):
    product_type: Literal["L", "M", "H"]

    air_temperature: float = Field(
        gt=0,
        le=500
    )

    process_temperature: float = Field(
        gt=0,
        le=500
    )

    rotational_speed: float = Field(
        gt=0,
        le=10000
    )

    torque: float = Field(
        ge=0,
        le=500
    )

    tool_wear: float = Field(
        ge=0,
        le=1000
    )


# 4. Sağlık kontrol endpoint'i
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
        "Type_H": int(data.product_type == "H"),
        "Type_L": int(data.product_type == "L"),
        "Type_M": int(data.product_type == "M")
    }

    # Özellikleri modelin beklediği sıraya getir
    X = pd.DataFrame([features]).reindex(
        columns=FEATURE_COLUMNS,
        fill_value=0
    )

    # Model tahmini
    failure_score = float(model.predict_proba(X)[0, 1])

    prediction = failure_score >= THRESHOLD

    # 6. Sensör verisini ve tahmini veritabanına kaydet
    try:
        with get_connection() as conn:
            with conn.cursor() as cur:

                # Sensör verisini kaydet
                cur.execute(
                    """
                    INSERT INTO live_sensor_data (
                        product_type,
                        air_temperature,
                        process_temperature,
                        rotational_speed,
                        torque,
                        tool_wear
                    )
                    VALUES (%s, %s, %s, %s, %s, %s)
                    RETURNING id;
                    """,
                    (
                        data.product_type,
                        data.air_temperature,
                        data.process_temperature,
                        data.rotational_speed,
                        data.torque,
                        data.tool_wear
                    )
                )

                sensor_data_id = cur.fetchone()[0]

                # Tahmin sonucunu kaydet
                cur.execute(
                    """
                    INSERT INTO live_predictions (
                        sensor_data_id,
                        failure_probability,
                        predicted_failure,
                        model_name,
                        threshold
                    )
                    VALUES (%s, %s, %s, %s, %s)
                    RETURNING id;
                    """,
                    (
                        sensor_data_id,
                        failure_score,
                        prediction,
                        model_paketi["model_name"],
                        THRESHOLD
                    )
                )

                prediction_id = cur.fetchone()[0]

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail="Tahmin veritabanına kaydedilemedi."
        ) from e

    # 7. API yanıtı
    return {
        "sensor_data_id": sensor_data_id,
        "prediction_id": prediction_id,
        "predicted_failure": int(prediction),
        "result": "Arıza riski" if prediction else "Normal",
        "failure_score": round(failure_score, 4),
        "threshold": THRESHOLD
    }


# 8. Tahmin geçmişini listeleme endpoint'i
@app.get("/predictions")
def get_predictions(
    limit: int = Query(default=10, ge=1, le=100)
):
    conn = get_connection()

    try:
        with conn.cursor() as cur:

            cur.execute(
                """
                SELECT
                    ls.id AS sensor_data_id,
                    lp.id AS prediction_id,
                    ls.product_type,
                    ls.air_temperature,
                    ls.process_temperature,
                    ls.rotational_speed,
                    ls.torque,
                    ls.tool_wear,
                    lp.failure_probability,
                    lp.predicted_failure,
                    lp.model_name,
                    lp.threshold,
                    lp.created_at
                FROM live_sensor_data AS ls
                INNER JOIN live_predictions AS lp
                    ON ls.id = lp.sensor_data_id
                ORDER BY lp.created_at DESC
                LIMIT %s;
                """,
                (limit,)
            )

            columns = [
                description.name
                for description in cur.description
            ]

            results = [
                dict(zip(columns, row))
                for row in cur.fetchall()
            ]

        return results

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail="Tahmin geçmişi alınamadı."
        ) from e

    finally:
        conn.close()
