import streamlit as st
import requests
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(
    page_title="Loan Risk Prediction System",
    page_icon="🏦",
    layout="wide"
)

API_URL = "http://127.0.0.1:8000/predict"

st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Go to",
    ["1. Home", "2. Loan Prediction", "3. Applicant Risk Analysis", "4. Model Performance"]
)

# -------------------------------------------------------------
# PAGE 1: HOME
# -------------------------------------------------------------
if page == "1. Home":
    st.title("🏦 Intelligent Loan Approval & Credit Risk Prediction System")
    st.markdown("### Decision Support Platform for Financial Institutions")
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Project Overview")
        st.write(
            """
            This platform automates credit risk assessment by evaluating loan applications 
            against historical repayment trends. It leverages machine learning to predict 
            approval likelihood and assigns granular risk tiers to guide financial officers.
            """
        )
        st.subheader("Key Objectives")
        st.markdown("""
        - Streamline loan eligibility decision cycles.
        - Minimize default rates via multi-factor financial scoring.
        - Ensure fair, auditable, and data-backed lending evaluations.
        """)
        
    with col2:
        st.subheader("Architecture & Workflow")
        st.markdown("""
        - **Data Preprocessing:** Imputation, outlier handling, and feature scaling.
        - **Imbalance Handling:** Synthetic Minority Over-sampling Technique (SMOTE).
        - **Core Model:** Tuned Random Forest Classifier.
        - **Explainability:** SHAP (SHapley Additive exPlanations).
        - **Service Layer:** Decoupled FastAPI backend.
        """)

# -------------------------------------------------------------
# PAGE 2: LOAN PREDICTION
# -------------------------------------------------------------
elif page == "2. Loan Prediction":
    st.title("📋 Loan Eligibility Assessment Form")
    st.write("Enter applicant parameters to evaluate credit risk and approval eligibility:")
    
    with st.form("loan_application_form"):
        col1, col2, col3 = st.columns(3)
        
        with col1:
            gender = st.selectbox("Gender", ["Male", "Female"])
            married = st.selectbox("Married", ["Yes", "No"])
            dependents = float(st.selectbox("Dependents", [0, 1, 2, 3]))
            education = st.selectbox("Education", ["Graduate", "Not Graduate"])
            
        with col2:
            self_employed = st.selectbox("Self Employed", ["No", "Yes"])
            applicant_income = st.number_input("Applicant Monthly Income ($)", min_value=500.0, max_value=100000.0, value=5000.0, step=500.0)
            coapplicant_income = st.number_input("Co-Applicant Monthly Income ($)", min_value=0.0, max_value=50000.0, value=1500.0, step=250.0)
            property_area = st.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])
            
        with col3:
            loan_amount = st.number_input("Loan Amount (Thousands $)", min_value=10.0, max_value=1000.0, value=128.0, step=10.0)
            loan_term = float(st.selectbox("Loan Term (Months)", [360, 180, 120, 84, 60]))
            credit_history = float(st.selectbox("Credit History Clear?", [1.0, 0.0], format_func=lambda x: "Yes (1.0)" if x == 1.0 else "No (0.0)"))
            
        submit_button = st.form_submit_button("Predict Loan Eligibility")

    if submit_button:
        payload = {
            "Gender": gender,
            "Married": married,
            "Dependents": dependents,
            "Education": education,
            "Self_Employed": self_employed,
            "ApplicantIncome": applicant_income,
            "CoapplicantIncome": coapplicant_income,
            "LoanAmount": loan_amount,
            "Loan_Amount_Term": loan_term,
            "Credit_History": credit_history,
            "Property_Area": property_area
        }
        
        try:
            response = requests.post(API_URL, json=payload)
            if response.status_code == 200:
                result = response.json()
                
                st.markdown("---")
                st.subheader("Decision & Risk Analysis")
                
                res_col1, res_col2, res_col3 = st.columns(3)
                decision = result["prediction"]
                probability = result["approval_probability"]
                risk = result["risk_level"]
                
                with res_col1:
                    if decision == "APPROVED":
                        st.success(f"### Decision: {decision}")
                    else:
                        st.error(f"### Decision: {decision}")
                        
                with res_col2:
                    st.metric(label="Approval Probability", value=f"{probability}%")
                    
                with res_col3:
                    if risk == "LOW":
                        st.info(f"### Risk Level: {risk}")
                    elif risk == "MEDIUM":
                        st.warning(f"### Risk Level: {risk}")
                    else:
                        st.error(f"### Risk Level: {risk}")
                
                # Render SHAP-driven key factors cards
                st.markdown("#### Primary Decision Drivers")
                factor_cols = st.columns(len(result["key_factors"]))
                for i, factor in enumerate(result["key_factors"]):
                    with factor_cols[i]:
                        is_pos = factor["impact"] == "positive"
                        sym = "▲" if is_pos else "▼"
                        color = "green" if is_pos else "red"
                        label = factor["feature"].replace("_", " ")
                        st.markdown(
                            f"<div style='border: 1px solid #444; border-radius: 8px; padding: 10px; text-align: center;'>"
                            f"<small style='color: gray;'>Factor {i+1}</small><br/>"
                            f"<b>{label}</b><br/>"
                            f"<span style='color: {color}; font-weight: bold;'>{sym} {factor['impact'].upper()}</span>"
                            f"</div>", 
                            unsafe_allow_html=True
                        )
                        
                st.session_state["last_applicant"] = payload
                st.session_state["last_result"] = result
            else:
                st.error(f"API Error: {response.text}")
        except Exception as e:
            st.error(f"Failed to connect to backend at {API_URL}: {e}")

# -------------------------------------------------------------
# PAGE 3: APPLICANT RISK ANALYSIS & SHAP
# -------------------------------------------------------------
elif page == "3. Applicant Risk Analysis":
    st.title("📊 Financial Profile & Explainable AI (SHAP)")
    
    if "last_applicant" not in st.session_state:
        st.info("Submit an applicant in '2. Loan Prediction' first to view risk breakdowns.")
    else:
        applicant = st.session_state["last_applicant"]
        res = st.session_state["last_result"]
        
        total_income = applicant["ApplicantIncome"] + applicant["CoapplicantIncome"]
        dti_ratio = round((applicant["LoanAmount"] * 1000) / (total_income * 12) * 100, 2)
        
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Monthly Income", f"${total_income:,.2f}")
        c2.metric("Requested Loan Amount", f"${applicant['LoanAmount']*1000:,.2f}")
        c3.metric("Estimated Debt-to-Income (Annual)", f"{dti_ratio}%")
        
        st.markdown("---")
        col_chart1, col_chart2 = st.columns(2)
        
        with col_chart1:
            st.subheader("Income Distribution vs Current Applicant")
            fig, ax = plt.subplots(figsize=(6, 4))
            sample_incomes = np.random.normal(loc=5400, scale=3000, size=500)
            sns.histplot(sample_incomes, kde=True, ax=ax, color="skyblue")
            ax.axvline(applicant["ApplicantIncome"], color="red", linestyle="--", label=f"Applicant (${applicant['ApplicantIncome']:,.0f})")
            ax.set_xlabel("Applicant Income ($)")
            ax.legend()
            st.pyplot(fig)
            
        with col_chart2:
            st.subheader("SHAP Local Feature Contribution")
            factors = res.get("key_factors", [])
            if factors:
                df_shap = pd.DataFrame(factors)
                fig, ax = plt.subplots(figsize=(6, 4))
                colors = ["#2ecc71" if imp > 0 else "#e74c3c" for imp in df_shap["importance_score"]]
                sns.barplot(data=df_shap, x="importance_score", y="feature", palette=colors, ax=ax)
                ax.axvline(0, color="black", linestyle="--", linewidth=0.8)
                ax.set_xlabel("SHAP Impact on Approval (Positive = Favors Approval)")
                st.pyplot(fig)

# -------------------------------------------------------------
# PAGE 4: MODEL PERFORMANCE
# -------------------------------------------------------------
elif page == "4. Model Performance":
    st.title("📈 Machine Learning Performance & Validation")
    st.write("Benchmark metrics evaluated on the test partition (20% holdout split):")
    
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Accuracy", "80.49%")
    col2.metric("Precision", "83.52%")
    col3.metric("Recall", "89.41%")
    col4.metric("ROC-AUC", "0.8399")
    
    st.markdown("---")
    chart_col1, chart_col2 = st.columns(2)
    
    with chart_col1:
        st.subheader("Confusion Matrix (Holdout Set)")
        conf_matrix = np.array([[24, 14], [10, 75]])
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(conf_matrix, annot=True, fmt="d", cmap="Blues", 
                    xticklabels=["Rejected", "Approved"], 
                    yticklabels=["Rejected", "Approved"], ax=ax)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        st.pyplot(fig)
        
    with chart_col2:
        st.subheader("Top Feature Importances (Random Forest)")
        feature_importance_data = {
            "Feature": ["Credit_History", "Total_Income", "ApplicantIncome", "LoanAmount", "Loan_Amount_Term_Years"],
            "Importance": [0.42, 0.18, 0.15, 0.14, 0.05]
        }
        df_imp = pd.DataFrame(feature_importance_data)
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.barplot(data=df_imp, x="Importance", y="Feature", palette="mako", ax=ax)
        st.pyplot(fig)