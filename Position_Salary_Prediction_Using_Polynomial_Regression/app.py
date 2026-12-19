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
    layout="wide"
)

# =====================================================
# CUSTOM PROFESSIONAL CSS
# =====================================================
st.markdown("""
<style>
    .stApp {
        background-color: #F7F9FC;
    }
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1100px;
    }

    /* Header */
    .header-container {
        background: #0F2A44;
        padding: 28px 32px;
        border-radius: 10px;
        margin-bottom: 24px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 12px;
    }
    .header-title {
        color: #FFFFFF;
        font-size: 26px;
        font-weight: 700;
        margin: 0;
        letter-spacing: -0.3px;
    }
    .header-subtitle {
        color: #9FB6CC;
        font-size: 14px;
        margin-top: 6px;
    }
    .header-badge {
        background: rgba(255, 255, 255, 0.1);
        color: #DCEBFA;
        font-size: 12px;
        font-weight: 500;
        padding: 6px 14px;
        border-radius: 20px;
        border: 1px solid rgba(255, 255, 255, 0.15);
    }

    /* Cards */
    .panel-card {
        background: #FFFFFF;
        border: 1px solid #E3EAF2;
        border-radius: 10px;
        padding: 24px;
        box-shadow: 0 1px 3px rgba(15, 42, 68, 0.04);
    }
    .panel-label {
        color: #5A6B7C;
        font-size: 12px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.8px;
        margin-bottom: 6px;
    }
    .panel-value {
        color: #0F2A44;
        font-size: 38px;
        font-weight: 700;
        letter-spacing: -0.5px;
        margin-top: 4px;
    }
    .panel-subvalue {
        color: #5A6B7C;
        font-size: 14px;
        margin-top: 6px;
    }
    .divider {
        height: 1px;
        background: #E3EAF2;
        margin: 18px 0;
    }
    .metric-row {
        display: flex;
        justify-content: space-between;
        font-size: 14px;
        color: #3A4C5E;
        padding: 6px 0;
    }
    .metric-row .label {
        color: #5A6B7C;
    }
    .metric-row .value {
        font-weight: 600;
        color: #0F2A44;
    }

    /* Footer */
    .footer {
        text-align: center;
        color: #8A9AAB;
        font-size: 12px;
        margin-top: 32px;
        padding: 16px;
        border-top: 1px solid #E3EAF2;
    }

    /* Streamlit widget tweaks */
    .stSlider label, .stNumberInput label {
        color: #0F2A44 !important;
        font-weight: 600 !important;
        font-size: 14px !important;
    }
    .stButton > button {
        background: #0F2A44;
        color: #FFFFFF;
        border: none;
        border-radius: 6px;
        padding: 10px 22px;
        font-size: 14px;
        font-weight: 600;
        width: 100%;
        transition: background 0.2s;
    }
    .stButton > button:hover {
        background: #1A3F63;
        color: #FFFFFF;
    }
</style>
""", unsafe_allow_html=True)

# =====================================================
# LOAD MODELS
# =====================================================
current_dir = os.path.dirname(os.path.abspath(__file__))

@st.cache_resource
def load_models():
    sys.modules['sklearn.preprocessing._data'] = preprocessing

    poly_path = os.path.join(current_dir, "poly_features.pkl")
    model_path = os.path.join(current_dir, "linear_model.pkl")

    poly_model = joblib.load(poly_path)
    linear_model = joblib.load(model_path)

    # Patch legacy PolynomialFeatures attributes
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

# Get the actual polynomial degree dynamically
poly_degree = getattr(poly_model, "degree", 4)

# =====================================================
# HEADER (uses dynamic degree)
# =====================================================
st.markdown(f"""
<div class="header-container">
    <div>
        <div class="header-title">Position Salary Prediction</div>
        <div class="header-subtitle">Polynomial Regression (Degree {poly_degree}) · Compensation Analytics</div>
    </div>
    <div class="header-badge">ML Model · Live</div>
</div>
""", unsafe_allow_html=True)

# =====================================================
# POSITION TITLES (from your dataset)
# =====================================================
POSITION_TITLES = {
    1: "Business Analyst",
    2: "Junior Consultant",
    3: "Senior Consultant",
    4: "Manager",
    5: "Country Manager",
    6: "Region Manager",
    7: "Partner",
    8: "Senior Partner",
    9: "C-Level Executive",
    10: "CEO"
}

# =====================================================
# MAIN LAYOUT
# =====================================================
left_col, right_col = st.columns([1, 1], gap="large")

with left_col:
    st.markdown('<div class="panel-card">', unsafe_allow_html=True)
    st.markdown("#### Configure Position")

    level = st.slider(
        "Position Level",
        min_value=1.0,
        max_value=10.0,
        value=5.5,
        step=0.1,
        help="1 = Business Analyst · 10 = CEO"
    )

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    predict_clicked = st.button("Generate Salary Estimate", use_container_width=True)

    st.markdown('</div>', unsafe_allow_html=True)

with right_col:
    st.markdown('<div class="panel-card">', unsafe_allow_html=True)

    if predict_clicked:
        try:
            input_data = np.array([[level]])
            input_poly = poly_model.transform(input_data)
            prediction = linear_model.predict(input_poly)[0]

            nearest_level = int(round(level))
            title = POSITION_TITLES.get(nearest_level, "—")

            st.markdown('<div class="panel-label">Estimated Annual Salary</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="panel-value">${prediction:,.2f}</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="panel-subvalue">Based on level {level:.1f} · {title}</div>', unsafe_allow_html=True)

            st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

            st.markdown(f'<div class="metric-row"><span class="label">Selected Level</span><span class="value">{level:.1f}</span></div>', unsafe_allow_html=True)
            st.markdown(f'<div class="metric-row"><span class="label">Approx. Position</span><span class="value">{title}</span></div>', unsafe_allow_html=True)
            st.markdown(f'<div class="metric-row"><span class="label">Model</span><span class="value">Polynomial Regression (deg {poly_degree})</span></div>', unsafe_allow_html=True)
            st.markdown(f'<div class="metric-row"><span class="label">Input Features</span><span class="value">Position Level</span></div>', unsafe_allow_html=True)

        except Exception as e:
            st.error(f"An error occurred during prediction: {e}")
    else:
        st.markdown('<div class="panel-label">Estimated Annual Salary</div>', unsafe_allow_html=True)
        st.markdown('<div class="panel-value">—</div>', unsafe_allow_html=True)
        st.markdown('<div class="panel-subvalue">Adjust the slider and click <b>Generate Salary Estimate</b> to see the result.</div>', unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

# =====================================================
# FOOTER
# =====================================================
st.markdown("""
<div class="footer">
    Position Salary Prediction · Polynomial Regression Project · Developed with Python & Streamlit
</div>
""", unsafe_allow_html=True)
