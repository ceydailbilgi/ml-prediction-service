# Telco Churn Prediction API

A machine-learning prediction service: a Random Forest churn model served through a **FastAPI** REST API with strict input validation, tests, and a **Docker** image.

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat&logo=fastapi&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat&logo=scikit-learn&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?style=flat&logo=docker&logoColor=white)

## Features
- **One scikit-learn `Pipeline`** (ordinal encoding + Random Forest) is saved and served, so training and inference use exactly the same preprocessing.
- **Input validation with Pydantic:** wrong categories, missing fields or out-of-range numbers return HTTP `422` instead of silently producing a wrong prediction.
- **Endpoints:** `GET /health` and `POST /predict` (returns prediction, probability and a low / medium / high risk level). Interactive docs at `/docs`.
- **Automated tests** (`pytest`) for valid requests and for invalid input.
- **Docker image** that trains the model at build time, so no binary model file is stored in Git.

## Results
Dataset: IBM Telco Customer Churn (7,043 customers, 26.5% churn). Stratified 80/20 split; metrics are from the held-out 20% test set (1,409 customers).

| Metric | Score |
|---|---|
| ROC-AUC | 0.901 |
| 5-fold CV ROC-AUC (train set) | 0.898 |
| Accuracy | 0.833 |
| Precision (churn class) | 0.654 |
| Recall (churn class) | 0.783 |
| F1 (churn class) | 0.713 |

### A note on data leakage
An earlier version of this project reported 96% accuracy and 0.987 ROC-AUC. Those numbers were inflated by the `Satisfaction Score` column: in this dataset every customer with a score of 1 or 2 churned and nobody with a 4 or 5 did, so the model was partly reading the answer. After removing it (together with the other columns that are only known after a customer churns), the honest performance is the ~0.90 ROC-AUC shown above.

## Run locally
```bash
git clone https://github.com/ceydailbilgi/ml-prediction-service.git
cd ml-prediction-service
pip install -r requirements.txt

python train.py                    # creates model.joblib and metrics.json
uvicorn app:app --reload           # API at http://127.0.0.1:8000  (docs: /docs)
```

### Example request
```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{
  "age": 45, "number_of_dependents": 0, "number_of_referrals": 1, "tenure_in_months": 5,
  "avg_monthly_gb_download": 20, "avg_monthly_long_distance_charges": 12.5,
  "monthly_charge": 85.5, "total_charges": 420.0, "married": "No", "offer": "None",
  "phone_service": "Yes", "multiple_lines": "No", "internet_type": "Fiber Optic",
  "online_security": "No", "online_backup": "No", "device_protection_plan": "No",
  "premium_tech_support": "No", "streaming_tv": "Yes", "streaming_movies": "Yes",
  "streaming_music": "No", "unlimited_data": "Yes", "contract": "Month-to-Month",
  "paperless_billing": "Yes", "payment_method": "Bank Withdrawal"
}'
```
Response:
```json
{"churn_prediction": 1, "churn_probability": 0.9583, "risk_level": "high"}
```
The exact probability can differ slightly between runs and library versions.

## Run with Docker
```bash
docker build -t telco-churn-api .
docker run -p 8000:8000 telco-churn-api
```
Then open http://localhost:8000/docs.

## Run the tests
```bash
pip install -r requirements-dev.txt
pytest
```

## Project structure
```
├── app.py                # FastAPI app, Pydantic input schema, /predict and /health
├── train.py              # data loading, training, evaluation, model export
├── features.py           # feature lists shared by training and serving
├── tests/test_api.py     # API tests
├── telco.csv             # IBM Telco Customer Churn sample dataset
├── metrics.json          # latest test-set metrics
├── Dockerfile
├── requirements.txt
└── requirements-dev.txt
```

## Limitations
- The dataset is an IBM sample dataset, so results show the workflow rather than real business performance.
- The Random Forest uses default-style settings with no hyperparameter search.
