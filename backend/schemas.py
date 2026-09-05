from pydantic import BaseModel, Field
from typing import Literal, List, Dict, Any

class LoanApplicantInput(BaseModel):
    Gender: Literal["Male", "Female"] = Field(..., example="Male")
    Married: Literal["Yes", "No"] = Field(..., example="Yes")
    Dependents: float = Field(..., ge=0, le=5, example=1.0)
    Education: Literal["Graduate", "Not Graduate"] = Field(..., example="Graduate")
    Self_Employed: Literal["Yes", "No"] = Field(..., example="No")
    ApplicantIncome: float = Field(..., gt=0, example=5000.0)
    CoapplicantIncome: float = Field(0.0, ge=0, example=1500.0)
    LoanAmount: float = Field(..., gt=0, example=128.0)
    Loan_Amount_Term: float = Field(360.0, gt=0, example=360.0)
    Credit_History: float = Field(..., ge=0.0, le=1.0, example=1.0)
    Property_Area: Literal["Urban", "Semiurban", "Rural"] = Field(..., example="Urban")

class LoanPredictionResponse(BaseModel):
    prediction: str
    approval_probability: float
    risk_level: str
    key_factors: List[Dict[str, Any]]