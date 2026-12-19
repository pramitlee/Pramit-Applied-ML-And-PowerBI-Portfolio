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

# =====================================================
# CUSTOM CSS THEME
# =====================================================
st.markdown("""
<style>
    .stApp {
        background-color: #F1F6FC;
    }
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 900px;
    }
    .main-header {
        background: linear-gradient(135deg, #123B67, #2878B8);
        padding: 30px;
        border-radius: 14px;
        color: white;
        margin-bottom: 25px;
        box-shadow: 0 5px 15px rgba(18, 59, 103, 0.15);
    }
    .main-header h1 {
        color: white;
        font-size: 32px;
        margin-bottom: 8px;
    }
    .main-header p {
        color: #DCEBFA;
        font-size: 16px;
        margin-bottom: 0;
    }
    .result-box {
        background: white;
        border-left: 6px solid #2878B8;
        padding: 22px;
        border-radius: 10px;
        margin-top: 20px;
        box-shadow: 0 3px 12px rgba(18, 59, 103, 0.08);
    }
    .result-title {
        color: #174B7A;
        font-size: 17px;
        font-weight: 600;
    }
    .result-value {
        font-size: 32px;
        font-weight: 700;
        color: #174B7A;
        margin-top: 8px;
    }
    .footer {
        text-align: center;
        color: #71869B;
        font-size: 13px;
        margin-top: 35px;
        padding: 15px;
        border-top: 1px solid #D5E5F5;
    }
</style>
""", unsafe_allow_html=True)

# =====================================================
# HEADER
# =====================================================
st.markdown("""
<div class="main-header">
    <h1>💼 Position Salary Prediction</h1>
    <p>Predict the salary based on the position level using Polynomial Regression (Degree 4).</p>
</div>
""", unsafe_allow_html=True)

# =====================================================
# LOAD TRAINED MODELS
# =====================================================
current_dir = os.path.dirname(os.path.abspath(__file__))

@st.cache_resource
def load_models():
    sys.modules['sklearn.preprocessing._data'] = preprocessing

    poly_path = os.path.join(current_dir, "poly_features.pkl")
    model_path = os.path.join(current_dir, "linear_model.pkl")

    poly_model = joblib.load(poly_path)
    linear_model = joblib.load(model_path)

    # Patch all legacy PolynomialFeatures attributes
    if not hasattr(poly_model, "_n_out_full"):
        poly_model._n_out_full = poly_model.n_output_features_
    if not hasattr(poly_model, "_max_degree"):
        poly_model._max_degree = poly_model.degree
    if not hasattr(poly_model, "_min_degree"):
        poly_model._min_degree = 0
    if not hasattr(poly_model, "n_input_features_"):
        poly_model.n_input_features_ = 1

    # Patch legacy LinearRegression attribute
    if not hasattr(linear_model, "positive"):
        linear_model.positive = False

    return poly_model, linear_model

poly_model, linear_model = load_models()

# =====================================================
# INPUT FORM
# =====================================================
with st.form("salary_form"):
    st.markdown("### Enter Position Details")
    
    # Added slider for a better UI experience alongside the number input
    level = st.slider(
        "Position Level", 
        min_value=1.0, 
        max_value=10.0, 
        value=5.5, 
        step=0.1,
        help="1 = Business Analyst, 10 = CEO. Drag to select."
    )
    
    submitted = st.form_submit_button("Predict Salary", use_container_width=True)

# =====================================================
# PREDICTION
# =====================================================
if submitted:
    try:
        input_data = np.array([[level]])
        input_poly = poly_model.transform(input_data)
        prediction = linear_model.predict(input_poly)[0]

        st.markdown(f"""
        <div class="result-box">
            <div class="result-title">ESTIMATED SALARY</div>
            <div class="result-value">${prediction:,.2f}</div>
        </div>
        """, unsafe_allow_html=True)
        
        st.caption("This is a model-based estimate based on the Polynomial Regression degree 4 model.")

    except Exception as e:
        st.error(f"An error occurred during prediction: {e}")

# =====================================================
# FOOTER
# =====================================================
st.markdown("""
<div class="footer">
    Position Salary Prediction | Polynomial Regression Project
    <br>
    Developed using Python and Streamlit
</div>
""", unsafe_allow_html=True)
