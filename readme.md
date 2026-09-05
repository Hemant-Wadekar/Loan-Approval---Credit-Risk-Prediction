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
│   └── EDA_and_Model_Training.ipynb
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

## 3. Machine Learning Pipeline

* **Exploratory Data Analysis & Imputation:**
* Categorical missing values (`Gender`, `Married`, `Credit_History`, `Dependents`) imputed using statistical mode.
* Numerical missing values (`LoanAmount`, `Loan_Amount_Term`) imputed using median to resist outlier skewing.


* **Feature Engineering:**
* Total Income = ApplicantIncome + CoapplicantIncome
* Loan Term in Years = Loan_Amount_Term / 12


* **Encoding & Scaling:**
* Numerical features transformed using `StandardScaler`.
* Categorical features transformed using `OneHotEncoder(handle_unknown='ignore')`.


* **Class Imbalance Resolution:**
* Synthetic Minority Over-sampling Technique (SMOTE) applied strictly to the training split.


* **Model Benchmarking:**
* Logistic Regression, Decision Tree, Random Forest, and XGBoost evaluated on Accuracy, Precision, Recall, F1-Score, and ROC-AUC.


* **Local Explainability:**
* Integrated `shap.TreeExplainer` to compute local feature attributions for individual prediction requests.



## 4. API Endpoints (FastAPI)

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/health` | Service health status check. |
| `GET` | `/model-info` | Metadata, classes, and expected feature count. |
| `POST` | `/predict` | Ingests applicant features; returns decision, probability, risk level, and top SHAP factors. |

## 5. Local Setup & Execution

### Prerequisites

* Python 3.9+ installed
* Virtual environment created and activated

### Installation

```bash
pip install -r requirements.txt

```

### Starting the Services

1. **Run the Backend API:**
```bash
uvicorn backend.app:app --reload --port 8000

```


Interactive Swagger Documentation is available at `http://127.0.0.1:8000/docs`.
2. **Run the Frontend UI (in a separate terminal):**
```bash
streamlit run frontend/streamlit_app.py

```
Dashboard is available at `http://localhost:8501`.

```

---
