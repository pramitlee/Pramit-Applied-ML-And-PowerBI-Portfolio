# Breast Cancer Classification Using Machine Learning

## Project Overview

This project uses Machine Learning to classify breast tumours as **Benign (B)** or **Malignant (M)** based on tumour characteristics.

A Support Vector Machine (SVM) classifier with a linear kernel is used to train the classification model.

The project also includes an interactive web application developed using Streamlit, allowing users to enter tumour measurements and obtain a model prediction.

## Technologies Used

- Python
- Jupyter Notebook
- NumPy
- Pandas
- Scikit-learn
- Matplotlib / Seaborn (if used in the notebook)
- Joblib
- Streamlit

## Dataset

The project uses the Breast Cancer Wisconsin dataset.

The dataset contains:
- An ID column
- A diagnosis column
- 30 numerical tumour features

The diagnosis is classified into two categories:

| Diagnosis | Meaning | Encoded Value |
|---|---|---|
| B | Benign | 0 |
| M | Malignant | 1 |

The 30 tumour features include measurements relating to radius, texture, perimeter, area, smoothness, compactness, concavity, symmetry and fractal dimension.

## Machine Learning Workflow

1. Import the required Python libraries.
2. Load and explore the dataset.
3. Perform data preprocessing.
4. Separate the independent variables (X) and target variable (y).
5. Encode the diagnosis labels.
6. Split the dataset into training and testing sets.
7. Train the Support Vector Machine classifier.
8. Evaluate the trained model.
9. Save the trained model using Joblib.
10. Integrate the saved model into a Streamlit application.

## Machine Learning Algorithm

**Support Vector Machine (SVM)**

- Algorithm: Support Vector Classifier (SVC)
- Kernel: Linear

The trained model is saved as:

`breast_cancer_svm.pkl`

## Project Structure

```text
Breast Cancer Classification Project/
│
├── Breast Cancer Classification.ipynb
├── breast-cancer.csv
├── app.py
├── breast_cancer_svm.pkl
├── requirements.txt
└── README.md
```

## Running the Streamlit Application

### Step 1: Clone the repository

```bash
git clone https://github.com/pramitlee/Pramit-Applied-ML-And-PowerBI-Portfolio.git
```

### Step 2: Navigate to the project folder

```bash
cd "Pramit-Applied-ML-And-PowerBI-Portfolio/Breast Cancer Classification Project"
```

### Step 3: Install the dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Run the application

```bash
python -m streamlit run app.py
```

The application will open in your browser, usually at:

`http://localhost:8501`

## Model Deployment

The trained SVM model is serialized using Joblib and loaded by the Streamlit application.

Users can enter the 30 tumour measurements through the application interface and receive a predicted classification:

- Benign (B)
- Malignant (M)

## Disclaimer

This project is developed for educational and machine learning demonstration purposes only. Its predictions are not a substitute for professional medical advice, clinical testing, or diagnosis.