# 🍔 Zomato Restaurant Success Predictor & AI Consultant
["https://zomato-success-classifier-jdvflgintnfcf6wvechtdu.streamlit.app"]

Data used :"https://drive.google.com/drive/folders/1Jkh0kJ16dv3FczVrGAsj4WIheOuQsdZj?usp=drive_link"

[![Python Version](https://img.shields.io/badge/python-3.9%20%7C%203.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![Framework](https://img.shields.io/badge/framework-Streamlit-FF4B4B.svg)](https://streamlit.io/)
[![Machine Learning](https://img.shields.io/badge/ML-Scikit--Learn-orange.svg)](https://scikit-learn.org/)
[![LLM Integration](https://img.shields.io/badge/LLM-Gemini%202.5%20Flash-blueviolet.svg)](https://ai.google.dev/)

An end-to-end data science and generative AI portfolio project that predicts restaurant success using Bangalore Zomato dataset. The project trains a **Random Forest Classifier** to predict success (defined as rating > 4.0/5 and votes > 100) and integrates **Google Gemini AI (`gemini-2.5-flash`)** to offer bespoke business consultations for the predicted restaurant profile.

---

## 🗺️ Project Architecture & Pipeline

Here is how data flows through the pipeline from raw dataset to ML prediction and generative suggestions:

```mermaid
graph TD
    A[Raw zomato.csv Dataset] --> B[01_eda.ipynb - Exploratory Analysis]
    B --> C[02_preprocessing_feature_engineering.ipynb - Processing Pipeline]
    C -->|Modular Steps| C1[Drop Duplicates]
    C1 --> C2[Numeric Cleaning & Imputation]
    C2 --> C3[Target Column 'Success' Creation]
    C3 --> C4[Feature Engineering: Popularity Score & Cost Categories]
    C4 --> D[80/20 Stratified Train/Test Split]
    D --> E[03_model_training.ipynb - Model Pipeline]
    E --> F[Baseline: Logistic Regression]
    E --> G[Main Model: Random Forest Classifier]
    F & G --> H[Save Models & Performance Charts to /outputs]
    H --> I[Streamlit App - app.py Dashboard]
    I -->|Successful Profile| J[Gemini AI Success Report]
    I -->|Unsuccessful Profile| K[Gemini AI Actionable Suggestions]
```

---

## 🌟 Key Features

* **Complete EDA**: Detailed exploratory notebooks visualizing cuisine distribution, rating correlations, average costs, and delivery impacts.
* **Modular Preprocessing Pipeline**: Custom functions written in portfolio-style Python cells to clean raw Zomato entries and handle sparse rest-types.
* **Dual Classifier Model**: Compares a Logistic Regression baseline against a Random Forest Classifier.
* **Streamlit Web Interface**: Premium, wide-layout user dashboard styled with custom CSS containing forms, metrics, and models visualizations.
* **Bespoke Gemini AI Business Advice**:
  * For **Successful Predictions**: Gemini suggests quick growth tactics and marketing reports.
  * For **Unsuccessful Predictions**: Gemini reads the configuration bottleneck (e.g. high cost, lack of delivery) and provides exactly **3 actionable suggestions** to increase the profile's success rate.
* **Strict Security Standards**: Dynamically loads `GEMINI_API_KEY` from `.env` using absolute pathing via `python-dotenv`. No keys are hardcoded.

---

## 📈 Model Performance & Evaluation

Models are evaluated on a stratified test set. Accuracy and F1 scores are summarized below:

| Classifier Model | Test Accuracy | Precision | Recall | F1-Score | Status |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (Baseline)** | 99.25% | 98.57% | 96.83% | 97.69% | Baseline |
| **Random Forest Classifier** | **99.34%** | **98.35%** | **97.66%** | **98.00%** | **Selected Model** |

*Note: The high metrics are due to the strong relationship between restaurant votes, median imputed rates, and the target classification rule (`votes > 100` & `rating > 4.0`).*

---

## 📂 Project Structure

```text
├── data/
│   ├── zomato.csv                 # Raw dataset (approx. 574 MB)
│   ├── cleaned_train.csv          # Preprocessed training dataset
│   └── cleaned_test.csv           # Preprocessed testing dataset
├── notebooks/
│   ├── 01_eda.ipynb               # Step-by-step Exploratory Data Analysis
│   ├── 02_preprocessing...ipynb   # Preprocessing and feature engineering pipeline
│   └── 03_model_training.ipynb    # Model training, evaluation, and saving
├── app/
│   └── app.py                     # Streamlit application UI & Gemini integration
├── outputs/
│   ├── random_forest_model.joblib # Saved Random Forest model
│   ├── logistic_regression_model.joblib
│   ├── metrics.json               # Final performance metrics
│   ├── feature_importances.png    # Matplotlib feature importances chart
│   └── confusion_matrix.png       # Confusion matrix heatmap
├── requirements.txt               # Required libraries
├── .env.example                   # Environment variable template
└── README.md                      # GitHub documentation
```

---

## 🚀 Getting Started

Follow these steps to run the pipeline or launch the Streamlit dashboard locally:

### 1. Requirements Setup
Ensure Python 3.9+ is installed, then download this repository:
```bash
# Install dependencies
pip install -r requirements.txt
```

### 2. Configure Environment Variables
Create a `.env` file in the project root:
```bash
cp .env.example .env
```
Open `.env` and fill in your Gemini API key:
```env
GEMINI_API_KEY="your_actual_gemini_api_key_here"
```

### 3. Run Notebooks (Optional)
To run the notebooks sequentially and regenerate dataset files and models:
```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_preprocessing_feature_engineering.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/03_model_training.ipynb
```

### 4. Run the Streamlit App
Start the Streamlit dashboard:
```bash
streamlit run app/app.py
```
Open your browser and navigate to **`http://localhost:8501/`** to interact with the application.

---

## 🛡️ License
Distributed under the MIT License. See `LICENSE` for more information.
