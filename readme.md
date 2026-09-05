# Intelligent Loan Approval & Credit Risk Prediction System

An end-to-end, decoupled machine learning platform designed to automate credit evaluation, predict loan default risk, and deliver explainable predictions using SHAP.

---

## 1. System Architecture

The application adopts a decoupled microservices-style architecture separating the inference engine from the user interface:

```text
[ Streamlit Frontend (Port 8501) ]
       │
       │ HTTP POST (JSON Payload)
       ▼
[ FastAPI Inference Service (Port 8000) ]
       │
       ├── Preprocessing Pipeline (scaler.pkl, encoder.pkl)
       ├── Classification Engine (loan_model.pkl)
       └── Explainable AI Engine (shap.TreeExplainer)
       │
       ▼ Returns Decision, Probability, Risk Tier & SHAP Factors
[ Streamlit Frontend UI Renders Results ]
```
## 2. Directory Structure

```text
loan-risk-prediction/
├── data/
│   └── loan_dataset.csv
├── notebooks/
│   
├── models/
│   ├── loan_model.pkl
│   ├── scaler.pkl
│   ├── encoder.pkl
│   ├── feature_columns.pkl
│   └── model_metadata.json
├── backend/
│   ├── app.py
│   ├── schemas.py
│   └── preprocessing.py
├── frontend/
│   ├── streamlit_app.py
│   └── utils/
├── requirements.txt
└── README.md

```
