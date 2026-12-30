
# Import required libraries

from fastapi import FastAPI
from pydantic import BaseModel, Field
import pandas as pd
import joblib


# Create FastAPI application

app = FastAPI(
    title="Coffee Sales Prediction API",
    description="API for predicting coffee transaction amounts using Machine Learning",
    version="1.0.0"
)


# Load trained ML model

model = joblib.load("model/sales_model.pkl")


# Define input data format

class CoffeeInput(BaseModel):

    coffee_name: str

    cash_type: str

    hour: int = Field(ge=0, le=23)

    day_of_week: int = Field(ge=0, le=6)

    month: int = Field(ge=1, le=12)


# Home API

@app.get("/")
def home():

    return {
        "message": "Welcome to Coffee Sales Prediction API",
        "status": "API is running successfully"
    }


# Prediction API

@app.post("/predict")
def predict_sales(data: CoffeeInput):

    # Prepare input data

    input_data = pd.DataFrame({
        "coffee_name": [data.coffee_name],
        "cash_type": [data.cash_type],
        "hour": [data.hour],
        "day_of_week": [data.day_of_week],
        "month": [data.month]
    })

    # Predict sales amount

    prediction = model.predict(input_data)[0]

    # Return prediction

    return {
        "coffee_name": data.coffee_name,
        "payment_method": data.cash_type,
        "predicted_sales_amount": round(float(prediction), 2),
        "currency": "INR"
    }
