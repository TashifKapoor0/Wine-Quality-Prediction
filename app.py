import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
import streamlit as st

# Load the dataset
data = pd.read_csv('WineQT.csv')

# Drop the 'Id' column
data = data.drop('Id', axis=1)

# Data Preprocessing
X = data.drop('quality', axis=1)
y = data['quality']

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale the features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Define models
models = {
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
    'SVM': SVC(random_state=42),
    'KNN': KNeighborsClassifier(),
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42)
}

# Train all models
trained_models = {}
for name, mdl in models.items():
    mdl.fit(X_train_scaled, y_train)
    trained_models[name] = mdl

# Prediction UI
st.title("Wine Quality Prediction")
st.header("Predict Wine Quality")
st.write("Select a model and enter the wine features below:")

# Model selection
selected_model_name = st.selectbox("Select Model", list(trained_models.keys()))

# Custom CSS for enhanced styling
st.markdown("""
    <style>
        .main {
            background-color: #f5f5f5;
            padding: 20px;
            border-radius: 10px;
            box-shadow: 0 4px 8px rgba(0, 0, 0, 0.1);
        }
        .stHeader {
            color: #2c3e50;
            font-family: 'Arial', sans-serif;
            text-align: center;
            margin-bottom: 20px;
        }
        .stText {
            color: #34495e;
            font-size: 16px;
            margin-bottom: 15px;
        }
        .stSlider > div > div > div {
            color: #2c3e50;
            font-weight: bold;
        }
        .stSlider label {
            color: #7f8c8d;
        }
        .stButton > button {
            background-color: #3498db;
            color: white;
            padding: 12px 24px;
            border: none;
            border-radius: 5px;
            cursor: pointer;
            font-size: 16px;
            transition: background-color 0.3s;
        }
        .stButton > button:hover {
            background-color: #2980b9;
        }
        .prediction-box {
            background-color: #ffffff;
            padding: 15px;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
            text-align: center;
            margin-top: 20px;
            border-left: 5px solid #27ae60;
        }
        .prediction-text {
            color: #27ae60;
            font-size: 20px;
            font-weight: bold;
            margin: 0;
        }
        /* Center the content */
        .block-container {
            max-width: 800px;
            margin: 0 auto;
        }
        .stSelectbox label {
            color: #7f8c8d;
            font-weight: bold;
        }
    </style>
""", unsafe_allow_html=True)

# Input sliders with enhanced layout
col1, col2 = st.columns(2)
with col1:
    fixed_acidity = st.slider("Fixed Acidity", min_value=4.0, max_value=16.0, value=7.4, step=0.1)
    volatile_acidity = st.slider("Volatile Acidity", min_value=0.0, max_value=2.0, value=0.7, step=0.01)
    citric_acid = st.slider("Citric Acid", min_value=0.0, max_value=1.0, value=0.0, step=0.01)
    residual_sugar = st.slider("Residual Sugar", min_value=0.0, max_value=16.0, value=1.9, step=0.1)
    chlorides = st.slider("Chlorides", min_value=0.0, max_value=1.0, value=0.076, step=0.001)
with col2:
    free_sulfur_dioxide = st.slider("Free Sulfur Dioxide", min_value=0.0, max_value=100.0, value=11.0, step=1.0)
    total_sulfur_dioxide = st.slider("Total Sulfur Dioxide", min_value=0.0, max_value=300.0, value=34.0, step=1.0)
    density = st.slider("Density", min_value=0.9, max_value=1.1, value=0.9978, step=0.0001)
    pH = st.slider("pH", min_value=2.5, max_value=4.5, value=3.51, step=0.01)
    sulphates = st.slider("Sulphates", min_value=0.0, max_value=2.0, value=0.56, step=0.01)
    alcohol = st.slider("Alcohol", min_value=8.0, max_value=15.0, value=9.4, step=0.1)

input_data = np.array([[fixed_acidity, volatile_acidity, citric_acid, residual_sugar, chlorides,
                        free_sulfur_dioxide, total_sulfur_dioxide, density, pH, sulphates, alcohol]])
input_scaled = scaler.transform(input_data)

if st.button("Predict"):
    model = trained_models[selected_model_name]
    prediction = model.predict(input_scaled)[0]
    st.markdown(f"""
        <div class="prediction-box">
            <p class="prediction-text">Predicted Wine Quality: {prediction}</p>
        </div>
    """, unsafe_allow_html=True)