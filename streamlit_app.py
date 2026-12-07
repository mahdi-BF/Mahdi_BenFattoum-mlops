import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000/predict"

st.set_page_config(
    page_title="Churn Prediction",
    page_icon="📊",
    layout="centered",
)

st.title("Customer Churn Prediction")
st.write("Predict whether a customer is likely to leave the bank.")

st.subheader("Customer Information")

with st.form("prediction_form"):

    credit_score = st.number_input(
        "Credit Score", min_value=300, max_value=900, value=600
    )

    gender = st.selectbox(
        "Gender",
        options=[0, 1],
        format_func=lambda x: "Female" if x == 0 else "Male",
    )

    age = st.number_input("Age", min_value=18, max_value=100, value=40)

    tenure = st.number_input("Tenure", min_value=0, max_value=10, value=3)

    balance = st.number_input("Balance", min_value=0.0, value=60000.0)

    num_products = st.number_input(
        "Number of Products", min_value=1, max_value=4, value=2
    )

    has_card = st.selectbox(
        "Has Credit Card",
        options=[1, 0],
        format_func=lambda x: "Yes" if x == 1 else "No",
    )

    active_member = st.selectbox(
        "Is Active Member",
        options=[1, 0],
        format_func=lambda x: "Yes" if x == 1 else "No",
    )

    salary = st.number_input("Estimated Salary", min_value=0.0, value=50000.0)

    submitted = st.form_submit_button("Predict Churn")

if submitted:

    data = {
        "CreditScore": credit_score,
        "Gender": gender,
        "Age": age,
        "Tenure": tenure,
        "Balance": balance,
        "NumOfProducts": num_products,
        "HasCrCard": has_card,
        "IsActiveMember": active_member,
        "EstimatedSalary": salary,
    }

    try:
        response = requests.post(API_URL, json=data, timeout=10)

        response.raise_for_status()

        result = response.json()["prediction"]

        if result == 1:
            st.error("The customer is likely to leave the bank.")
        else:
            st.success("The customer is likely to stay with the bank.")

    except requests.exceptions.RequestException as error:
        st.error(f"API connection error: {error}")
