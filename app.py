from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib

from model_pipeline import load_model, predict

# Chargement du modèle et du scaler
MODEL_PATH = "model.joblib"
SCALER_PATH = "scaler.joblib"

model = load_model(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

# Création de l'application FastAPI
app = FastAPI(title="Churn Prediction API")


# Structure des données reçues
class PredictionInput(BaseModel):
    CreditScore: int
    Gender: int
    Age: int
    Tenure: int
    Balance: float
    NumOfProducts: int
    HasCrCard: int
    IsActiveMember: int
    EstimatedSalary: float


# Endpoint de prédiction
@app.post("/predict")
def predict_endpoint(data: PredictionInput):
    try:
        features = [
            data.CreditScore,
            data.Gender,
            data.Age,
            data.Tenure,
            data.Balance,
            data.NumOfProducts,
            data.HasCrCard,
            data.IsActiveMember,
            data.EstimatedSalary,
        ]

        result = predict(model, scaler, features)

        return {"prediction": result}

    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
