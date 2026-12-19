import streamlit as st
import joblib
import sys
from sklearn import preprocessing
import numpy as np
import os

# =====================================================
# PAGE CONFIGURATION
# =====================================================
st.set_page_config(
    page_title="Position Salary Prediction",
    page_icon="💼",
    layout="centered"
)

st.title("💼 Position Salary Prediction")
st.write("Predict the salary based on the position level using Polynomial Regression (Degree 4).")

# =====================================================
# LOAD TRAINED MODELS
# =====================================================
current_dir = os.path.dirname(os.path.abspath(__file__))

@st.cache_resource
def load_models():
    # Map old module path to new module (must be INSIDE the function)
    sys.modules['sklearn.preprocessing._data'] = preprocessing

    poly_path = os.path.join(current_dir, "poly_features.pkl")
    model_path = os.path.join(current_dir, "linear_model.pkl")

    poly_model = joblib.load(poly_path)
    linear_model = joblib.load(model_path)

    # ---- Patch all legacy PolynomialFeatures attributes ----
    if not hasattr(poly_model, "_n_out_full"):
        poly_model._n_out_full = poly_model.n_output_features_

    if not hasattr(poly_model, "_max_degree"):
        poly_model._max_degree = poly_model.degree

    if not hasattr(poly_model, "_min_degree"):
        poly_model._min_degree = 0

    if not hasattr(poly_model, "n_input_features_"):
        poly_model.n_input_features_ = 1

    # ---- Patch legacy LinearRegression attributes ----
    if not hasattr(linear_model, "positive"):
        linear_model.positive = False

    return poly_model, linear_model

poly_model, linear_model = load_models()

# =====================================================
# INPUT FORM
# =====================================================
st.markdown("### Enter Position Details")

with st.form("salary_form"):
    level = st.number_input(
        "Position Level (1 to 10)",
        min_value=1.0,
        max_value=10.0,
        value=5.5,
        step=0.1,
        help="1 = Business Analyst, 10 = CEO. You can enter decimals (e.g., 6.5)."
    )

    submitted = st.form_submit_button("Predict Salary")

# =====================================================
# PREDICTION
# =====================================================
if submitted:
    try:
        # 1. Convert input to a 2D numpy array
        input_data = np.array([[level]])

        # 2. Transform the input using PolynomialFeatures (degree=4)
        input_poly = poly_model.transform(input_data)

        # 3. Predict using the LinearRegression model
        prediction = linear_model.predict(input_poly)[0]

        # Display result
        st.success("Prediction completed successfully!")
        st.metric(
            label="Estimated Salary",
            value=f"${prediction:,.2f}"
        )

    except Exception as e:
        st.error(f"An error occurred during prediction: {e}")
