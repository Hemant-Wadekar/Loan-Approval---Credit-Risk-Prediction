import os
import json
import joblib
import numpy as np
import pandas as pd

# Load exported models and metadata
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")

scaler = joblib.load(os.path.join(MODELS_DIR, "scaler.pkl"))
encoder = joblib.load(os.path.join(MODELS_DIR, "encoder.pkl"))

with open(os.path.join(MODELS_DIR, "model_metadata.json"), "r") as f:
    metadata = json.load(f)

num_cols = metadata["num_cols"]
cat_cols = metadata["cat_cols"]

def preprocess_applicant_data(raw_dict: dict) -> np.ndarray:
    df = pd.DataFrame([raw_dict])

    # Feature Engineering (must match training pipeline)
    df['Total_Income'] = df['ApplicantIncome'] + df['CoapplicantIncome']
    df['Loan_Amount_Term_Years'] = df['Loan_Amount_Term'] / 12

    # Scale numerical features
    num_features = scaler.transform(df[num_cols])

    # Encode categorical features
    cat_features = encoder.transform(df[cat_cols])

    # Combine all transformed features
    processed_features = np.hstack([num_features, cat_features])
    return processed_features