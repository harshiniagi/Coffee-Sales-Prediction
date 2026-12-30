
import streamlit as st
import pandas as pd
import joblib
from datetime import date, time

# Page configuration
st.set_page_config(
    page_title="Coffee Sales Prediction",
    page_icon="☕",
    layout="wide"
)

# Load trained model
@st.cache_resource
def load_model():
    return joblib.load("model/sales_model.pkl")

model = load_model()

# Load dataset
@st.cache_data
def load_data():
    return pd.read_csv("dataset/coffee_sales.csv")

df = load_data()

# Main title - only once
st.title("☕ Coffee Sales Prediction System")

st.write(
    "Enter coffee transaction details to predict "
    "the expected sales amount using Machine Learning."
)

st.divider()

# Sidebar navigation - only once
st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Page",
    ["Sales Prediction", "Sales Overview"],
    key="main_navigation"
)

# --------------------------------
# PAGE 1: SALES PREDICTION
# --------------------------------

if page == "Sales Prediction":

    st.header("Enter Coffee Details")

    col1, col2 = st.columns(2)

    with col1:

        coffee_name = st.selectbox(
            "Select Coffee",
            sorted(df["coffee_name"].dropna().unique()),
            key="coffee_select"
        )

        cash_type = st.selectbox(
            "Payment Method",
            sorted(df["cash_type"].dropna().unique()),
            key="payment_select"
        )

    with col2:

        selected_date = st.date_input(
            "Select Date",
            value=date.today(),
            key="date_select"
        )

        selected_time = st.time_input(
            "Select Time",
            value=time(10, 0),
            key="time_select"
        )

    st.write("")

    if st.button(
        "Predict Sales Amount",
        type="primary",
        key="prediction_button"
    ):

        input_data = pd.DataFrame({
            "coffee_name": [coffee_name],
            "cash_type": [cash_type],
            "hour": [selected_time.hour],
            "day_of_week": [selected_date.weekday()],
            "month": [selected_date.month]
        })

        prediction = model.predict(input_data)[0]

        st.success("Prediction Completed Successfully!")

        st.metric(
            "Predicted Sales Amount",
            f"₹{prediction:.2f}"
        )

        st.info(
            f"Coffee: {coffee_name} | "
            f"Payment: {cash_type}"
        )

# --------------------------------
# PAGE 2: SALES OVERVIEW
# --------------------------------

elif page == "Sales Overview":

    st.header("Coffee Sales Overview")

    total_sales = df["money"].sum()

    total_transactions = len(df)

    average_sales = df["money"].mean()

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Sales",
        f"₹{total_sales:,.2f}"
    )

    col2.metric(
        "Total Transactions",
        total_transactions
    )

    col3.metric(
        "Average Sales",
        f"₹{average_sales:.2f}"
    )

    st.divider()

    st.subheader("Sales by Coffee")

    coffee_sales = (
        df.groupby("coffee_name")["money"]
        .sum()
        .sort_values(ascending=False)
    )

    st.bar_chart(coffee_sales)

    st.subheader("Sales by Payment Method")

    payment_sales = df.groupby("cash_type")["money"].sum()

    st.bar_chart(payment_sales)

    st.subheader("Complete Sales Dataset")

    st.dataframe(df, use_container_width=True)
