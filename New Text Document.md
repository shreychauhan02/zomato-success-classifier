I'm building a restaurant success prediction portfolio project using the 
Zomato restaurant dataset.

Dataset: zomato.csv (download from kaggle.com/datasets/abhijitdahatonde/zomato-restaurants-dataset)
Columns: restaurant name, restaurant type, rate (out of 5), num of ratings, 
avg cost (two people), online_order, table booking, cuisines type

---

CODE STYLE
Simple, readable code in small functions, each doing one clear thing, called 
sequentially with printed output after each step (df.head(), df.shape, 
value_counts(), isnull().sum()). No heavy comments, no over-engineering, 
no excessive try/except. Beginner-to-intermediate portfolio style — clear 
and walkthrough-style, not production code.

---

PROJECT STRUCTURE

/data/zomato.csv
/data/ (cleaned outputs saved here too)
/notebooks/
  01_eda.ipynb
  02_preprocessing_feature_engineering.ipynb
  03_model_training.ipynb
/app/
  app.py (Streamlit)
/outputs/ (models, charts, metrics)
requirements.txt
README.md

---

NOTEBOOK 1 — 01_eda.ipynb

- Load zomato.csv → df.head(), df.shape, df.info()
- Null check per column, printed sorted
- Top rated restaurants: sort by rate, show top 10
- Most common cuisines: split cuisines type column, count, bar chart top 10
- Online order impact: groupby online_order → average rate bar chart
- Cost vs rating: scatter plot avg cost vs rate
- Restaurant type comparison: top 5 most common types only → average rate bar chart
- Print short "Observations" summary at end noting what needs cleaning

---

NOTEBOOK 2 — 02_preprocessing_feature_engineering.ipynb

Each step as its own small function, called one after another, 
printing before/after:

- drop_duplicates(df)
- fill_missing_values(df) → fill rate and avg cost nulls with median
- create_cost_category(df) → Budget (<300), Mid (300–800), Premium (>800)
- create_popularity_score(df) → Popularity_Score = rate × num_of_ratings
- encode_online_order(df) → True/False to 1/0
- encode_table_booking(df) → True/False to 1/0
- group_restaurant_type(df) → keep Quick Bites, Casual Dining, Cafe as-is; 
  everything else → "Other"
- create_success_target(df) → Success = 1 if rate > 4 AND num_of_ratings > 100, else 0
- Print final class balance for Success
- Box plot: Popularity_Score distribution for Success=1 vs Success=0
- Train/test split (80/20, stratified on Success)
- Save cleaned_train.csv and cleaned_test.csv to /data

---

NOTEBOOK 3 — 03_model_training.ipynb

- Load cleaned_train.csv and cleaned_test.csv
- Features: avg cost, num_of_ratings, online_order encoded, 
  table booking encoded, Popularity_Score, Cost_Category (one-hot), 
  Restaurant_Type_Grouped (one-hot)
- Target: Success
- Train Logistic Regression (baseline)
- Train Random Forest Classifier (main model)
- Evaluate both: accuracy, precision, recall, F1, confusion matrix
- Print side-by-side comparison table
- Save confusion matrix heatmap to /outputs
- Save feature importance bar chart to /outputs
- Save both models to /outputs using joblib
- Save metrics to /outputs/metrics.json

---

STREAMLIT APP — /app/app.py

Clean, interactive app:

- Title + short project description at top
- Input fields:
    avg cost (number input)
    num of ratings (number input)
    online_order (checkbox)
    table booking (checkbox)
    cuisine (dropdown — top cuisines)
    restaurant type (dropdown — grouped types)

- "Predict Success" button
- On click: load saved Random Forest model → build feature row → predict
- Show result in colored result card (Success / Not Successful)

- Conditional AI suggestion (integrated bonus feature):
    If "Not Successful" → call Gemini API (key from GEMINI_API_KEY env var, 
    using google-generativeai library) with the restaurant's input values, 
    asking for 3 specific actionable suggestions to improve success based 
    on the weak features
    If "Successful" → call Gemini asking for a short note on what's working 
    well for this restaurant profile
    Display AI response in a clearly labeled card below the prediction

- "Model Comparison" section below: Logistic Regression vs Random Forest 
  metrics side by side using st.metric()
- Display saved feature importance chart and confusion matrix image
- Sidebar: dataset source, tech stack
- Use st.set_page_config(layout="wide"), st.columns, st.container with 
  borders for polished look

---

REQUIREMENTS — requirements.txt

pandas
scikit-learn
google-generativeai
streamlit
matplotlib
seaborn
joblib

---

README.md sections:
- Problem statement
- Dataset source
- Preprocessing & feature engineering summary
- Model comparison results
- How the AI suggestion feature works
- How to run each notebook and the app

---


