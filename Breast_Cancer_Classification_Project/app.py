
import streamlit as st
import joblib
import numpy as np
from pathlib import Path

# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Breast Cancer Classification",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# =====================================================
# CUSTOM BLUE THEME
# =====================================================

st.markdown("""
<style>

/* Main application background */
.stApp {
    background-color: #F1F6FC;
}

/* Remove default top spacing */
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1200px;
}

/* Main header */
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

/* Section headings */
.section-heading {
    color: #174B7A;
    font-size: 21px;
    font-weight: 700;
    padding-bottom: 10px;
    border-bottom: 2px solid #D5E5F5;
    margin-top: 15px;
    margin-bottom: 20px;
}

/* Input labels */
.stNumberInput label {
    color: #294B6B !important;
    font-weight: 600 !important;
}

/* Input fields */
.stNumberInput input {
    background-color: white !important;
    border: 1px solid #C8D9EA !important;
    border-radius: 7px !important;
    color: #183B5B !important;
}

/* Input focus */
.stNumberInput input:focus {
    border-color: #2878B8 !important;
    box-shadow: 0 0 0 1px #2878B8 !important;
}

/* Predict button */
.stButton > button {
    background: linear-gradient(135deg, #174B7A, #2878B8);
    color: white;
    border: none;
    border-radius: 8px;
    padding: 12px 28px;
    font-size: 16px;
    font-weight: 600;
    width: 100%;
    transition: 0.3s;
}

.stButton > button:hover {
    background: linear-gradient(135deg, #10365B, #1B6098);
    color: white;
    border: none;
}

/* Result panel */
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
    font-size: 27px;
    font-weight: 700;
    margin-top: 8px;
}

/* Footer */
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
# LOAD TRAINED MODEL
# =====================================================

# LOAD TRAINED MODEL
# =====================================================
import warnings
from sklearn.exceptions import InconsistentVersionWarning

warnings.filterwarnings("ignore", category=InconsistentVersionWarning)

MODEL_PATH = Path(__file__).parent / "breast_cancer_svm.pkl"

model = joblib.load(MODEL_PATH)

# Fix for old scikit-learn version compatibility
if not hasattr(model, "positive"):
    model.positive = False
if not hasattr(model, "_probA"):
    model._probA = np.array([])
if not hasattr(model, "_probB"):
    model._probB = np.array([])
# Fix for old scikit-learn version compatibility
if not hasattr(model, "positive"):
    model.positive = False
# =====================================================
# HEADER
# =====================================================

st.markdown("""
<div class="main-header">
    <h1>🩺 Breast Cancer Classification</h1>
    <p>
        Machine Learning Based Diagnostic Prediction
        | Support Vector Machine (SVM)
    </p>
</div>
""", unsafe_allow_html=True)

st.write(
    "Enter the tumour measurements below to obtain "
    "a prediction from the trained machine learning model."
)

# =====================================================
# ORIGINAL 30 FEATURES
# DO NOT CHANGE THEIR ORDER
# =====================================================

feature_names = [
    "radius_mean", "texture_mean", "perimeter_mean", "area_mean",
    "smoothness_mean", "compactness_mean", "concavity_mean",
    "concave points_mean", "symmetry_mean", "fractal_dimension_mean",

    "radius_se", "texture_se", "perimeter_se", "area_se",
    "smoothness_se", "compactness_se", "concavity_se",
    "concave points_se", "symmetry_se", "fractal_dimension_se",

    "radius_worst", "texture_worst", "perimeter_worst", "area_worst",
    "smoothness_worst", "compactness_worst", "concavity_worst",
    "concave points_worst", "symmetry_worst", "fractal_dimension_worst"
]

# =====================================================
# INPUT FORM
# =====================================================

inputs = []

with st.form("prediction_form"):

    # MEAN MEASUREMENTS
    st.markdown(
        '<div class="section-heading">📊 Mean Measurements</div>',
        unsafe_allow_html=True
    )

    for i in range(0, 10, 3):

        columns = st.columns(3)

        for j, column in enumerate(columns):

            if i + j < 10:

                index = i + j

                with column:

                    value = st.number_input(
                        feature_names[index],
                        min_value=0.0,
                        value=0.0,
                        format="%.6f"
                    )

                    inputs.append(value)

    st.markdown("---")

    # STANDARD ERROR MEASUREMENTS
    st.markdown(
        '<div class="section-heading">📈 Standard Error Measurements</div>',
        unsafe_allow_html=True
    )

    for i in range(10, 20, 3):

        columns = st.columns(3)

        for j, column in enumerate(columns):

            if i + j < 20:

                index = i + j

                with column:

                    value = st.number_input(
                        feature_names[index],
                        min_value=0.0,
                        value=0.0,
                        format="%.6f"
                    )

                    inputs.append(value)

    st.markdown("---")

    # WORST MEASUREMENTS
    st.markdown(
        '<div class="section-heading">📉 Worst Measurements</div>',
        unsafe_allow_html=True
    )

    for i in range(20, 30, 3):

        columns = st.columns(3)

        for j, column in enumerate(columns):

            if i + j < 30:

                index = i + j

                with column:

                    value = st.number_input(
                        feature_names[index],
                        min_value=0.0,
                        value=0.0,
                        format="%.6f"
                    )

                    inputs.append(value)

    st.markdown("---")

    submitted = st.form_submit_button("🔍 Predict Diagnosis")

# =====================================================
# PREDICTION
# =====================================================

if submitted:

    if all(value == 0.0 for value in inputs):

        st.warning("Please enter valid tumour measurements.")

    else:

        prediction = model.predict(
            np.array(inputs).reshape(1, -1)
        )

        st.markdown(
            '<div class="result-box">',
            unsafe_allow_html=True
        )

        st.markdown(
            '<div class="result-title">MODEL PREDICTION RESULT</div>',
            unsafe_allow_html=True
        )

        if prediction[0] == 1:

            st.markdown(
                '<div class="result-value" style="color:#C0392B;">'
                'Malignant (M)</div>',
                unsafe_allow_html=True
            )

        else:

            st.markdown(
                '<div class="result-value" style="color:#218653;">'
                'Benign (B)</div>',
                unsafe_allow_html=True
            )

        st.markdown('</div>', unsafe_allow_html=True)

        st.caption(
            "Educational machine learning demonstration only. "
            "This prediction is not a medical diagnosis."
        )

# =====================================================
# FOOTER
# =====================================================

st.markdown("""
<div class="footer">
    Breast Cancer Classification | SVM Machine Learning Project
    <br>
    Developed using Python and Streamlit
</div>
""", unsafe_allow_html=True)
