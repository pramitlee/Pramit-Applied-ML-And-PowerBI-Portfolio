import joblib
import pandas as pd
import streamlit as st


# --------------------------------------------------
# Load the trained model
# Keep insurance_pred.pkl in the same folder as app.py.
# --------------------------------------------------
@st.cache_resource
@st.cache_resource
def load_model():
    import warnings
    from sklearn.exceptions import InconsistentVersionWarning
    
    # Suppress the version warning
    warnings.filterwarnings("ignore", category=InconsistentVersionWarning)
    
    # Load the model and manually inject the missing 'positive' attribute
    model = joblib.load("Insurance_Charge_Prediction_Using_Multiple_Linear_Regression/insurance_pred.pkl")
    
    # Fix for the old 0.22.1 pickle file
    if not hasattr(model, "positive"):
        model.positive = False
        
    return model

model = load_model()


# --------------------------------------------------
# Streamlit page configuration
# --------------------------------------------------
st.set_page_config(
    page_title="Insurance Charge Prediction",
    page_icon="💰",
    layout="centered"
)

st.title("Insurance Charge Prediction")
st.write(
    "Enter the details below to estimate the insurance charges "
    "using the trained Multiple Linear Regression model."
)


# --------------------------------------------------
# Collect input values
# --------------------------------------------------
with st.form("insurance_prediction_form"):
    age = st.number_input(
        "Age",
        min_value=18,
        max_value=100,
        value=30,
        step=1
    )

    sex_choice = st.selectbox(
        "Sex",
        options=["Male", "Female"]
    )

    bmi = st.number_input(
        "BMI",
        min_value=10.0,
        max_value=100.0,
        value=25.0,
        step=0.1,
        format="%.2f"
    )

    children = st.number_input(
        "Number of children",
        min_value=0,
        max_value=20,
        value=0,
        step=1
    )

    smoker_choice = st.selectbox(
        "Smoking status",
        options=["No", "Yes"]
    )

    region_choice = st.selectbox(
        "Region",
        options=["Southwest", "Southeast", "Northeast", "Northwest"]
    )

    submitted = st.form_submit_button("Predict Insurance Charges")


# --------------------------------------------------
# Convert categorical inputs using the same mappings
# used while training the model in the notebook.
# --------------------------------------------------
if submitted:
    sex = 1 if sex_choice == "Male" else 0
    smoker = 1 if smoker_choice == "Yes" else 0

    region_mapping = {
        "Southeast": 1,
        "Southwest": 0,
        "Northeast": 2,
        "Northwest": 3
    }
    region = region_mapping[region_choice]

    # Feature order must match the model's training data:
    # age, sex, bmi, children, smoker, region
    input_data = pd.DataFrame({
        "age": [age],
        "sex": [sex],
        "bmi": [bmi],
        "children": [children],
        "smoker": [smoker],
        "region": [region]
    })

    try:
        prediction = model.predict(input_data)[0]

        st.success("Prediction completed successfully.")
        st.metric(
            label="Estimated Insurance Charges",
            value=f"${prediction:,.2f}"
        )
        st.caption(
            "This is a model-based estimate, not an insurance quote."
        )

    except Exception as error:
        st.error(
            "The prediction could not be generated. "
            "Please check that insurance_pred.pkl was created with "
            "the same feature order and a compatible scikit-learn version."
        )
        st.exception(error)
