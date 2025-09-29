1. 🍷 Wine Quality Prediction App

This project is a **Streamlit web app** that predicts the quality of wine based on its chemical properties.  
It provides an interactive interface to test different machine learning models and visualize predictions.

2. ✨ Features

- 🔢 Input wine characteristics (fixed acidity, volatile acidity, citric acid, residual sugar, etc.) via sliders.  
- 🧠 Choose from multiple ML models:
  - Random Forest Classifier
  - Gradient Boosting Classifier
  - Support Vector Machine (SVM)
  - K-Nearest Neighbors (KNN)
  - Logistic Regression
- 📊 Predict the **wine quality score** (0–10 scale).
- 🎨 Modern UI/UX with custom CSS styling for a better user experience.

3. 🛠️ Tech Stack

- **Python 3.8+**
- **Streamlit** – interactive UI
- **Pandas, NumPy** – data preprocessing
- **Scikit-learn** – machine learning models

4. 📂 Project Structure

wine-quality-prediction/
│── app.py # Main Streamlit app
│── WineQT.csv # Dataset (wine characteristics & quality scores)
│── requirements.txt # Python dependencies
│── README.md # Project documentation
│── .gitignore # Ignore unnecessary files

5. 🚀 Getting Started

1. Clone the repository:

git clone https://github.com/<your-username>/wine-quality-prediction.git
cd wine-quality-prediction

2. Install dependencies:

pip install -r requirements.txt

3. Run the app:

streamlit run app.py
App will open in your browser at http://localhost:8501.

6. 📊 Dataset:

File: WineQT.csv

Features:
Fixed Acidity
Volatile Acidity
Citric Acid
Residual Sugar
Chlorides
Free Sulfur Dioxide
Total Sulfur Dioxide
Density
pH
Sulphates
Alcohol

Target:
Quality (integer value between 0–10)