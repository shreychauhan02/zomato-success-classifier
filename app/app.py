import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import os
import google.generativeai as genai
from dotenv import load_dotenv

# Helper for absolute path resolutions
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Load environment variables (API Key)
load_dotenv(os.path.join(BASE_DIR, '.env'))

# Configure page
st.set_page_config(
    page_title="Zomato Restaurant Success Predictor",
    page_icon="🍔",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom premium styling
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    .main-title {
        font-size: 2.8rem;
        font-weight: 700;
        color: #FF4B4B;
        margin-bottom: 0px;
        padding-bottom: 0px;
    }
    
    .sub-title {
        font-size: 1.1rem;
        color: #5A5A5A;
        margin-top: 5px;
        margin-bottom: 25px;
    }
    
    .card {
        padding: 1.5rem;
        border-radius: 12px;
        margin-bottom: 1.2rem;
        border: 1px solid #E0E0E0;
    }
    
    .success-prediction {
        background-color: #E8F5E9;
        border-left: 6px solid #4CAF50;
        color: #2E7D32;
    }
    
    .fail-prediction {
        background-color: #FFEBEE;
        border-left: 6px solid #F44336;
        color: #C62828;
    }
    
    .ai-feedback {
        background-color: #E8F0FE;
        border-left: 6px solid #1A73E8;
        color: #185ABC;
    }
    
    .section-header {
        font-size: 1.5rem;
        font-weight: 600;
        color: #202124;
        margin-top: 25px;
        margin-bottom: 15px;
        border-bottom: 1px solid #E0E0E0;
        padding-bottom: 5px;
    }
    </style>
""", unsafe_allow_html=True)

METRICS_PATH = os.path.join(BASE_DIR, 'outputs', 'metrics.json')
RF_MODEL_PATH = os.path.join(BASE_DIR, 'outputs', 'random_forest_model.joblib')
FEAT_IMP_PATH = os.path.join(BASE_DIR, 'outputs', 'feature_importances.png')
CONF_MAT_PATH = os.path.join(BASE_DIR, 'outputs', 'confusion_matrix.png')

@st.cache_resource
def load_assets():
    """Loads and caches the trained Random Forest model and metadata."""
    if not os.path.exists(RF_MODEL_PATH) or not os.path.exists(METRICS_PATH):
        return None, None
    
    model = joblib.load(RF_MODEL_PATH)
    with open(METRICS_PATH, 'r') as f:
        metrics = json.load(f)
    
    return model, metrics

rf_model, metadata = load_assets()

# Sidebar Setup
st.sidebar.image("https://img.icons8.com/color/144/zomato.png", width=100)
st.sidebar.title("Zomato Success Predictor")
st.sidebar.markdown("""
Explore what makes a restaurant successful based on historical Bangalore Zomato dataset.
""")

st.sidebar.header("Dataset Details")
st.sidebar.markdown("""
* **Source**: [Zomato Restaurants Dataset on Kaggle](https://www.kaggle.com/datasets/abhijitdahatonde/zomato-restaurants-dataset)
* **Goal**: Predict whether a restaurant is successful (Rating > 4.0 and > 100 ratings).
""")

st.sidebar.header("Tech Stack")
st.sidebar.markdown("""
* **Framework**: Streamlit
* **Model**: Random Forest Classifier
* **LLM**: Gemini 2.5 Flash
* **Libraries**: `scikit-learn`, `pandas`, `google-generativeai`, `python-dotenv`
""")

# Main Content Layout
st.markdown('<p class="main-title">🍔 Restaurant Success Predictor</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-title">Enter a restaurant profile below to predict its success probability and receive tailored AI improvement advice.</p>', unsafe_allow_html=True)

if rf_model is None or metadata is None:
    st.error("⚠️ Trained model assets and metrics.json were not found in the `/outputs` folder. Please execute the notebook pipeline `03_model_training.ipynb` first.")
else:
    # Set up layout columns
    col_input, col_results = st.columns([1, 1], gap="large")
    
    with col_input:
        st.subheader("🛠️ Restaurant Configuration")
        
        # User input fields
        avg_cost = st.number_input("Average Cost for Two (INR)", min_value=50, max_value=10000, value=500, step=50, help="Approximate cost for two people dining.")
        votes = st.number_input("Number of Ratings (Votes)", min_value=0, max_value=100000, value=150, step=10, help="Total rating votes received.")
        
        c1, c2 = st.columns(2)
        with c1:
            online_order = st.checkbox("Offers Online Order?", value=True)
        with c2:
            table_booking = st.checkbox("Offers Table Booking?", value=False)
            
        cuisine = st.selectbox(
            "Primary Cuisine",
            options=['North Indian', 'Chinese', 'South Indian', 'Fast Food', 'Biryani', 'Mughlai', 'Desserts', 'Beverages', 'Italian', 'Continental']
        )
        
        rest_type = st.selectbox(
            "Restaurant Type Group",
            options=['Quick Bites', 'Casual Dining', 'Cafe', 'Other'],
            help="Grouped restaurant types based on frequency."
        )
        
        predict_btn = st.button("🔮 Predict Success", type="primary", use_container_width=True)

    with col_results:
        st.subheader("📊 Success Prediction & Insights")
        
        if predict_btn:
            # Extract configuration info
            median_rate = metadata.get('median_rate', 3.7)
            feature_columns = metadata.get('feature_columns', [])
            
            # Preprocess inputs
            # Determine cost category
            if avg_cost < 300:
                cost_category = 'Budget'
            elif avg_cost <= 800:
                cost_category = 'Mid'
            else:
                cost_category = 'Premium'
                
            # Build input row matching model feature columns
            input_row = {col: 0.0 for col in feature_columns}
            
            # Numerical and binary inputs
            input_row['approx_cost(for two people)'] = float(avg_cost)
            input_row['votes'] = float(votes)
            input_row['online_order'] = int(online_order)
            input_row['table_booking'] = int(table_booking)
            input_row['Popularity_Score'] = float(median_rate * votes)
            
            # One-hot encoded inputs
            cost_cat_col = f"Cost_Category_{cost_category}"
            if cost_cat_col in input_row:
                input_row[cost_cat_col] = 1.0
                
            type_col = f"Restaurant_Type_Grouped_{rest_type}"
            if type_col in input_row:
                input_row[type_col] = 1.0
                
            # Convert to DataFrame
            input_df = pd.DataFrame([input_row])[feature_columns]
            
            # Make prediction
            prediction = rf_model.predict(input_df)[0]
            probability = rf_model.predict_proba(input_df)[0][1]
            
            # Display Prediction Card
            if prediction == 1:
                st.markdown(f"""
                    <div class="card success-prediction">
                        <h3>🎉 Successful Profile</h3>
                        <p>Our model predicts this restaurant profile is <b>Successful</b> with a probability of <b>{probability:.1%}</b>.</p>
                        <p>Successful restaurants consistently maintain a rating above 4.0 and gather more than 100 votes.</p>
                    </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                    <div class="card fail-prediction">
                        <h3>⚠️ Unsuccessful Profile</h3>
                        <p>Our model predicts this restaurant profile is <b>Not Successful</b> with a probability of <b>{(1 - probability):.1%}</b>.</p>
                        <p>Adjusting factors like online ordering, average cost, or focusing on gathering more user feedback may improve success probability.</p>
                    </div>
                """, unsafe_allow_html=True)
                
            # Calling Gemini API for suggestions
            st.write("---")
            st.subheader("🤖 Gemini AI Suggestions")
            
            gemini_api_key = os.getenv("GEMINI_API_KEY")
            
            if not gemini_api_key:
                st.warning("🔑 GEMINI_API_KEY environment variable is not configured. Please check your `.env` file to enable AI suggestion reports.")
            else:
                with st.spinner("Consulting Gemini AI suggestion engine..."):
                    try:
                        # Initialize generative AI client
                        genai.configure(api_key=gemini_api_key)
                        model = genai.GenerativeModel("gemini-2.5-flash")
                        
                        # Build prompt based on prediction
                        if prediction == 1:
                            prompt = f"""
                            The Random Forest model has predicted that the following restaurant profile will be SUCCESSFUL (rating > 4.0 and votes > 100):
                            - Primary Cuisine: {cuisine}
                            - Restaurant Type: {rest_type}
                            - Average Cost for Two: {avg_cost} INR
                            - Offers Online Ordering: {'Yes' if online_order else 'No'}
                            - Offers Table Booking: {'Yes' if table_booking else 'No'}
                            - Current Number of Ratings (Votes): {votes}

                            Provide a short, analytical success report (maximum 3 bullet points, concise) explaining:
                            1. Why this combination of attributes works well.
                            2. Suggest a quick growth strategy to build on this success.
                            Keep it professional, encouraging, and highly specific to the restaurant profile attributes provided. Do not use generic filler text.
                            """
                        else:
                            prompt = f"""
                            The Random Forest model has predicted that the following restaurant profile will be UNSUCCESSFUL (rating <= 4.0 or votes <= 100):
                            - Primary Cuisine: {cuisine}
                            - Restaurant Type: {rest_type}
                            - Average Cost for Two: {avg_cost} INR
                            - Offers Online Ordering: {'Yes' if online_order else 'No'}
                            - Offers Table Booking: {'Yes' if table_booking else 'No'}
                            - Current Number of Ratings (Votes): {votes}

                            Based on these weak features, formulate exactly 3 specific, highly actionable improvement strategies to elevate the restaurant's rating and customer engagement.
                            Highlight the adjustments needed for cost, online ordering, or table booking if those are bottlenecking success.
                            Format your response as a professional bulleted list (3 points, concise, direct). Do not use generic filler text.
                            """
                        
                        response = model.generate_content(prompt)
                        
                        # Display feedback in styled container
                        st.markdown(f"""
                            <div class="card ai-feedback">
                                <h4>✨ Actionable Suggestions from Gemini AI</h4>
                                <div style="font-size: 0.95rem; line-height: 1.5;">
                                    {response.text.replace('* ', '• ').replace('\n', '<br>')}
                                </div>
                            </div>
                        """, unsafe_allow_html=True)
                    except Exception as e:
                        st.error(f"Failed to fetch suggestions from Gemini AI: {str(e)}")
        else:
            st.info("ℹ️ Configure the restaurant details on the left and click **Predict Success** to view the results.")

    # Model Performance & Insights Section (Full Width below)
    st.markdown('<p class="section-header">📊 Model Performance & Deep Insights</p>', unsafe_allow_html=True)
    
    # Showcase metrics comparison
    lr_metrics = metadata.get('logistic_regression', {})
    rf_metrics = metadata.get('random_forest', {})
    
    col_lr, col_rf = st.columns(2)
    
    with col_lr:
        st.markdown("<h4 style='text-align: center; color: #5F6368;'>Baseline: Logistic Regression</h4>", unsafe_allow_html=True)
        m_lr1, m_lr2, m_lr3, m_lr4 = st.columns(4)
        m_lr1.metric("Accuracy", f"{lr_metrics.get('accuracy', 0):.2%}")
        m_lr2.metric("Precision", f"{lr_metrics.get('precision', 0):.2%}")
        m_lr3.metric("Recall", f"{lr_metrics.get('recall', 0):.2%}")
        m_lr4.metric("F1-Score", f"{lr_metrics.get('f1_score', 0):.2%}")
        
    with col_rf:
        st.markdown("<h4 style='text-align: center; color: #1A73E8;'>Main Model: Random Forest</h4>", unsafe_allow_html=True)
        m_rf1, m_rf2, m_rf3, m_rf4 = st.columns(4)
        m_rf1.metric("Accuracy", f"{rf_metrics.get('accuracy', 0):.2%}", delta=f"+{rf_metrics.get('accuracy', 0) - lr_metrics.get('accuracy', 0):.2%}")
        m_rf2.metric("Precision", f"{rf_metrics.get('precision', 0):.2%}", delta=f"{rf_metrics.get('precision', 0) - lr_metrics.get('precision', 0):.2%}")
        m_rf3.metric("Recall", f"{rf_metrics.get('recall', 0):.2%}", delta=f"+{rf_metrics.get('recall', 0) - lr_metrics.get('recall', 0):.2%}")
        m_rf4.metric("F1-Score", f"{rf_metrics.get('f1_score', 0):.2%}", delta=f"+{rf_metrics.get('f1_score', 0) - lr_metrics.get('f1_score', 0):.2%}")

    # Visualizations side by side
    st.write("")
    col_chart1, col_chart2 = st.columns(2)
    
    with col_chart1:
        if os.path.exists(FEAT_IMP_PATH):
            st.image(FEAT_IMP_PATH, caption="Feature Importance (Random Forest)", use_container_width=True)
        else:
            st.warning("Feature importance plot not found.")
            
    with col_chart2:
        if os.path.exists(CONF_MAT_PATH):
            st.image(CONF_MAT_PATH, caption="Confusion Matrix Heatmap (Random Forest)", use_container_width=True)
        else:
            st.warning("Confusion matrix plot not found.")
