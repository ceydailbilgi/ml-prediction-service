from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

# FastAPI örneği
app = FastAPI(title="Telco Churn Prediction API")

# Kaydedilmiş modelleri yükle
model = joblib.load('model.pkl')
encoders = joblib.load('encoders.pkl')
feature_names = joblib.load('feature_names.pkl')

@app.get("/")
def home():
    return {"message": "Telco Churn Prediction API Çalışıyor!"}

@app.post("/predict")
def predict(data: dict):
    # Gelen JSON verisini DataFrame'e çevir
    df_input = pd.DataFrame([data])
    
    # Eksik metin alanlarını doldur
    if 'Offer' in df_input.columns:
        df_input['Offer'] = df_input['Offer'].fillna('None')
    if 'Internet Type' in df_input.columns:
        df_input['Internet Type'] = df_input['Internet Type'].fillna('None')

    # Label Encoding uygula
    for col, le in encoders.items():
        if col in df_input.columns:
            df_input[col] = df_input[col].astype(str).map(
                lambda s: le.transform([s])[0] if s in le.classes_ else 0
            )

    # Kolon sırasını model ile aynı yap
    df_input = df_input.reindex(columns=feature_names, fill_value=0)

    # Tahmin yap
    prediction = model.predict(df_input)[0]
    probability = model.predict_proba(df_input)[0][1]

    return {
        "churn_prediction": int(prediction),
        "churn_probability": round(float(probability), 4),
        "status": "Müşteri Ayrılabilir (Churn)" if prediction == 1 else "Müşteri Kalıcı"
    }