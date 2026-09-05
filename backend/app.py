import os
import joblib
import numpy as np
import shap
from fastapi import FastAPI, HTTPException
from backend.schemas import LoanApplicantInput, LoanPredictionResponse
from backend.preprocessing import preprocess_applicant_data

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")

app = FastAPI(
    title="Loan Risk Prediction API",
    description="Credit risk evaluation service with SHAP explainability",
    version="1.0.0"
)

# Load production model and feature schema
model = joblib.load(os.path.join(MODELS_DIR, "loan_model.pkl"))
feature_names = joblib.load(os.path.join(MODELS_DIR, "feature_columns.pkl"))

# Initialize TreeExplainer for the Random Forest model
explainer = shap.TreeExplainer(model)

@app.get("/health")
def health_check():
    return {"status": "healthy", "service": "Loan Risk API"}

@app.get("/model-info")
def model_info():
    return {
        "model_type": type(model).__name__,
        "features_expected": model.n_features_in_,
        "classes": [int(c) for c in model.classes_]
    }

@app.post("/predict", response_model=LoanPredictionResponse)
def predict_loan_status(applicant: LoanApplicantInput):
    try:
        # Preprocess incoming data
        processed_input = preprocess_applicant_data(applicant.model_dump())

        # Predict class and probability
        prediction_class = model.predict(processed_input)[0]
        probabilities = model.predict_proba(processed_input)[0]
        approval_prob = round(float(probabilities[1]) * 100, 2)

        # Risk classification
        if approval_prob >= 70.0:
            risk_level = "LOW"
            decision = "APPROVED"
        elif approval_prob >= 45.0:
            risk_level = "MEDIUM"
            decision = "APPROVED" if prediction_class == 1 else "REJECTED"
        else:
            risk_level = "HIGH"
            decision = "REJECTED"

        # Calculate SHAP values for class 1 (Approval)
        shap_values = explainer.shap_values(processed_input)
        
        # Handle SHAP output shapes across library versions
        if isinstance(shap_values, list):
            sample_shap = shap_values[1][0]
        elif len(shap_values.shape) == 3:
            sample_shap = shap_values[0, :, 1]
        else:
            sample_shap = shap_values[0]

        # Extract top 4 most impactful features
        factor_records = []
        indexed_impacts = sorted(
            list(enumerate(sample_shap)),
            key=lambda x: abs(x[1]),
            reverse=True
        )[:5]

        for idx, impact in indexed_impacts:
            factor_records.append({
                "feature": feature_names[idx],
                "impact": "positive" if impact > 0 else "negative",
                "importance_score": round(float(impact), 4)
            })

        return LoanPredictionResponse(
            prediction=decision,
            approval_probability=approval_prob,
            risk_level=risk_level,
            key_factors=factor_records
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))