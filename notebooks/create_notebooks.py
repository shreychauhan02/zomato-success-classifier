import json
import os

def create_notebook(filepath, cells):
    nb = {
        "cells": cells,
        "metadata": {},
        "nbformat": 4,
        "nbformat_minor": 2
    }
    # Ensure directory exists
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(nb, f, indent=1)
    print(f"Successfully generated notebook: {filepath}")

# Helper to create markdown cells
def md_cell(lines):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in lines]
    }

# Helper to create code cells
def code_cell(lines):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in lines]
    }

# --- Notebook 1: 01_eda.ipynb ---
nb1_cells = [
    md_cell([
        "# Zomato Restaurant Success Prediction - Part 1: Exploratory Data Analysis",
        "",
        "This notebook contains the exploratory data analysis (EDA) for the Zomato restaurant success prediction project.",
        "We will explore the dataset, check for missing values, analyze distributions, and investigate what factors relate to restaurant success."
    ]),
    code_cell([
        "import pandas as pd",
        "import matplotlib.pyplot as plt",
        "import seaborn as sns",
        "import os",
        "",
        "# Set plotting styles",
        "sns.set_theme(style='whitegrid')",
        "plt.rcParams['figure.figsize'] = (10, 6)"
    ]),
    md_cell([
        "## 1. Load Dataset",
        "Let's load the dataset `zomato.csv` and show basic info."
    ]),
    code_cell([
        "# Load zomato.csv",
        "df = pd.read_csv('../data/zomato.csv')",
        "",
        "print('--- df.head() ---')",
        "print(df.head(3))",
        "print('\\n--- df.shape ---')",
        "print(df.shape)",
        "print('\\n--- df.info() ---')",
        "df.info()"
    ]),
    md_cell([
        "## 2. Null Check Per Column",
        "We'll print the sorted counts of null values across all columns."
    ]),
    code_cell([
        "null_counts = df.isnull().sum().sort_values(ascending=False)",
        "print('Null counts per column (sorted):')",
        "print(null_counts)"
    ]),
    md_cell([
        "## 3. Clean Columns for EDA Visualizations",
        "Since the raw rating (`rate`) and average cost (`approx_cost(for two people)`) columns are strings, we will parse them into numeric formats so we can perform calculations and plotting."
    ]),
    code_cell([
        "def clean_rate_val(val):",
        "    if pd.isna(val):",
        "        return None",
        "    val_str = str(val).split('/')[0].strip()",
        "    if val_str in ['NEW', '-']:",
        "        return None",
        "    try:",
        "        return float(val_str)",
        "    except:",
        "        return None",
        "",
        "def clean_cost_val(val):",
        "    if pd.isna(val):",
        "        return None",
        "    val_str = str(val).replace(',', '').strip()",
        "    try:",
        "        return float(val_str)",
        "    except:",
        "        return None",
        "",
        "df['cleaned_rate'] = df['rate'].apply(clean_rate_val)",
        "df['cleaned_cost'] = df['approx_cost(for two people)'].apply(clean_cost_val)",
        "print(df[['rate', 'cleaned_rate', 'approx_cost(for two people)', 'cleaned_cost']].head())"
    ]),
    md_cell([
        "## 4. Top Rated Restaurants",
        "Let's look at the top 10 rated unique restaurants."
    ]),
    code_cell([
        "# Drop duplicates of name to find unique top rated restaurants",
        "top_rated = df.dropna(subset=['cleaned_rate']).drop_duplicates('name').sort_values(by='cleaned_rate', ascending=False)",
        "print('Top 10 rated unique restaurants:')",
        "print(top_rated[['name', 'cleaned_rate', 'votes']].head(10))"
    ]),
    md_cell([
        "## 5. Most Common Cuisines",
        "Let's split the cuisines column, count the occurrences, and plot the top 10."
    ]),
    code_cell([
        "cuisines_series = df['cuisines'].dropna().str.split(', ').explode()",
        "top_cuisines = cuisines_series.value_counts().head(10)",
        "print('Top 10 most common cuisines:')",
        "print(top_cuisines)",
        "",
        "# Bar chart of top 10 cuisines",
        "plt.figure()",
        "sns.barplot(x=top_cuisines.values, y=top_cuisines.index, palette='viridis')",
        "plt.title('Top 10 Most Common Cuisines')",
        "plt.xlabel('Count')",
        "plt.ylabel('Cuisine')",
        "plt.tight_layout()",
        "plt.show()"
    ]),
    md_cell([
        "## 6. Online Order Impact on Average Rating",
        "Let's see if restaurants offering online orders tend to have higher average ratings."
    ]),
    code_cell([
        "online_impact = df.groupby('online_order')['cleaned_rate'].mean().reset_index()",
        "print('Average rating by online order availability:')",
        "print(online_impact)",
        "",
        "# Bar chart",
        "plt.figure()",
        "sns.barplot(x='online_order', y='cleaned_rate', data=online_impact, palette='pastel')",
        "plt.title('Online Order Impact on Average Rating')",
        "plt.xlabel('Online Order Available')",
        "plt.ylabel('Average Rating')",
        "plt.ylim(0, 5)",
        "plt.show()"
    ]),
    md_cell([
        "## 7. Average Cost vs Rating",
        "Let's plot a scatter plot of average cost against ratings."
    ]),
    code_cell([
        "# Plotting a random sample of 5000 points to keep plot readable",
        "sample_df = df.dropna(subset=['cleaned_cost', 'cleaned_rate']).sample(n=min(len(df.dropna(subset=['cleaned_cost', 'cleaned_rate'])), 5000), random_state=42)",
        "plt.figure()",
        "sns.scatterplot(x='cleaned_cost', y='cleaned_rate', data=sample_df, alpha=0.3, color='purple')",
        "plt.title('Average Cost for Two vs Rating')",
        "plt.xlabel('Average Cost for Two')",
        "plt.ylabel('Rating')",
        "plt.show()"
    ]),
    md_cell([
        "## 8. Restaurant Type Comparison",
        "Let's compare the average rating of the top 5 most common restaurant types."
    ]),
    code_cell([
        "top_5_types = df['rest_type'].value_counts().head(5).index",
        "df_top_types = df[df['rest_type'].isin(top_5_types)]",
        "type_comparison = df_top_types.groupby('rest_type')['cleaned_rate'].mean().sort_values(ascending=False).reset_index()",
        "print('Average rating of top 5 restaurant types:')",
        "print(type_comparison)",
        "",
        "# Bar chart",
        "plt.figure()",
        "sns.barplot(x='cleaned_rate', y='rest_type', data=type_comparison, palette='muted')",
        "plt.title('Average Rating of Top 5 Restaurant Types')",
        "plt.xlabel('Average Rating')",
        "plt.ylabel('Restaurant Type')",
        "plt.xlim(0, 5)",
        "plt.show()"
    ]),
    md_cell([
        "## 9. Observations Summary",
        "Here we print a summary of what needs to be cleaned in Notebook 2."
    ]),
    code_cell([
        "print('Observations Summary:')",
        "print('1. Duplicates need to be dropped.')",
        "print('2. Rating column contains string format \"X.Y/5\" and \"NEW\"/\"-\" placeholds. These must be cleaned to float and nulls filled.')",
        "print('3. Column approx_cost contains commas and is an object type. Commas need removal, and nulls need to be filled.')",
        "print('4. For both rate and cost, missing values should be filled with their respective median values.')",
        "print('5. Online order and table booking (book_table) columns should be mapped from \"Yes\"/\"No\" to 1/0.')",
        "print('6. Sparse restaurant types should be grouped into \"Other\" to keep features clean.')",
        "print('7. Success target needs to be defined as rate > 4 and votes > 100.')"
    ])
]

# --- Notebook 2: 02_preprocessing_feature_engineering.ipynb ---
nb2_cells = [
    md_cell([
        "# Zomato Restaurant Success Prediction - Part 2: Preprocessing and Feature Engineering",
        "",
        "This notebook handles data cleaning, preprocessing, feature creation, and splits the data into train and test sets.",
        "We'll execute the steps sequentially in modular functions."
    ]),
    code_cell([
        "import pandas as pd",
        "import numpy as np",
        "import matplotlib.pyplot as plt",
        "import seaborn as sns",
        "from sklearn.model_selection import train_test_split",
        "",
        "sns.set_theme(style='whitegrid')",
        "plt.rcParams['figure.figsize'] = (10, 6)"
    ]),
    md_cell([
        "## 1. Load Dataset",
        "Let's load the raw `zomato.csv`."
    ]),
    code_cell([
        "df = pd.read_csv('../data/zomato.csv')",
        "print('Loaded dataset shape:', df.shape)"
    ]),
    md_cell([
        "## 2. Drop Duplicates",
        "Drop all duplicate rows in the dataset."
    ]),
    code_cell([
        "def drop_duplicates(df):",
        "    print(f'Before dropping duplicates: {df.shape}')",
        "    df = df.drop_duplicates()",
        "    print(f'After dropping duplicates: {df.shape}')",
        "    return df",
        "",
        "df = drop_duplicates(df)"
    ]),
    md_cell([
        "## 3. Fill Missing Values",
        "Clean `rate` and `approx_cost(for two people)` to numeric, then fill their nulls with the median."
    ]),
    code_cell([
        "def fill_missing_values(df):",
        "    # Clean rate column",
        "    df['rate'] = df['rate'].astype(str).str.split('/').str[0].str.strip()",
        "    df['rate'] = df['rate'].replace(['NEW', '-'], np.nan)",
        "    df['rate'] = pd.to_numeric(df['rate'], errors='coerce')",
        "    ",
        "    # Clean approx_cost column",
        "    df['approx_cost(for two people)'] = df['approx_cost(for two people)'].astype(str).str.replace(',', '').str.strip()",
        "    df['approx_cost(for two people)'] = pd.to_numeric(df['approx_cost(for two people)'], errors='coerce')",
        "    ",
        "    # Medians",
        "    rate_median = df['rate'].median()",
        "    cost_median = df['approx_cost(for two people)'].median()",
        "    print(f'Calculated Medians -> Rate: {rate_median}, Avg Cost: {cost_median}')",
        "    ",
        "    print('Nulls before filling:')",
        "    print(df[['rate', 'approx_cost(for two people)']].isnull().sum())",
        "    ",
        "    df['rate'] = df['rate'].fillna(rate_median)",
        "    df['approx_cost(for two people)'] = df['approx_cost(for two people)'].fillna(cost_median)",
        "    ",
        "    print('\\nNulls after filling:')",
        "    print(df[['rate', 'approx_cost(for two people)']].isnull().sum())",
        "    return df",
        "",
        "df = fill_missing_values(df)"
    ]),
    md_cell([
        "## 4. Create Cost Category",
        "Create cost categories based on `approx_cost(for two people)`: Budget (<300), Mid (300-800), and Premium (>800)."
    ]),
    code_cell([
        "def create_cost_category(df):",
        "    def categorize(cost):",
        "        if cost < 300:",
        "            return 'Budget'",
        "        elif cost <= 800:",
        "            return 'Mid'",
        "        else:",
        "            return 'Premium'",
        "    df['Cost_Category'] = df['approx_cost(for two people)'].apply(categorize)",
        "    print('Cost Category counts:')",
        "    print(df['Cost_Category'].value_counts())",
        "    return df",
        "",
        "df = create_cost_category(df)"
    ]),
    md_cell([
        "## 5. Create Popularity Score",
        "Create a popularity score column: `Popularity_Score = rate * votes` (where votes represents num of ratings)."
    ]),
    code_cell([
        "def create_popularity_score(df):",
        "    df['Popularity_Score'] = df['rate'] * df['votes']",
        "    print('Popularity Score description:')",
        "    print(df['Popularity_Score'].describe())",
        "    return df",
        "",
        "df = create_popularity_score(df)"
    ]),
    md_cell([
        "## 6. Encode Online Order",
        "Encode the `online_order` Yes/No to 1/0."
    ]),
    code_cell([
        "def encode_online_order(df):",
        "    df['online_order'] = df['online_order'].map({'Yes': 1, 'No': 0, True: 1, False: 0}).fillna(0).astype(int)",
        "    print('Online Order value counts:')",
        "    print(df['online_order'].value_counts())",
        "    return df",
        "",
        "df = encode_online_order(df)"
    ]),
    md_cell([
        "## 7. Encode Table Booking",
        "Encode the table booking column `book_table` Yes/No to 1/0, and rename to `table_booking`."
    ]),
    code_cell([
        "def encode_table_booking(df):",
        "    df['table_booking'] = df['book_table'].map({'Yes': 1, 'No': 0, True: 1, False: 0}).fillna(0).astype(int)",
        "    print('Table Booking value counts:')",
        "    print(df['table_booking'].value_counts())",
        "    return df",
        "",
        "df = encode_table_booking(df)"
    ]),
    md_cell([
        "## 8. Group Restaurant Type",
        "Group the restaurant types: Keep `Quick Bites`, `Casual Dining`, and `Cafe` as is, and group everything else to `Other`."
    ]),
    code_cell([
        "def group_restaurant_type(df):",
        "    df['Restaurant_Type_Grouped'] = df['rest_type'].apply(",
        "        lambda x: x if x in ['Quick Bites', 'Casual Dining', 'Cafe'] else 'Other'",
        "    )",
        "    print('Grouped Restaurant Type value counts:')",
        "    print(df['Restaurant_Type_Grouped'].value_counts())",
        "    return df",
        "",
        "df = group_restaurant_type(df)"
    ]),
    md_cell([
        "## 9. Create Success Target",
        "We'll define `Success` as 1 if the rating is > 4.0 AND number of ratings (`votes`) is > 100, else 0."
    ]),
    code_cell([
        "def create_success_target(df):",
        "    df['Success'] = ((df['rate'] > 4.0) & (df['votes'] > 100)).astype(int)",
        "    print('Success class balance:')",
        "    print(df['Success'].value_counts())",
        "    print('Success class balance (normalized):')",
        "    print(df['Success'].value_counts(normalize=True))",
        "    return df",
        "",
        "df = create_success_target(df)"
    ]),
    md_cell([
        "## 10. Popularity Score Box Plot",
        "Create a box plot showing Popularity Score distribution across successful and unsuccessful classes."
    ]),
    code_cell([
        "plt.figure()",
        "sns.boxplot(x='Success', y='Popularity_Score', data=df, palette='Set2')",
        "plt.title('Popularity Score Distribution by Success Class')",
        "plt.xlabel('Success (1 = Yes, 0 = No)')",
        "plt.ylabel('Popularity Score')",
        "plt.show()"
    ]),
    md_cell([
        "## 11. Train/Test Split",
        "Split the preprocessed dataset into an 80/20 train/test split, stratifying on the `Success` label, then save to `/data`."
    ]),
    code_cell([
        "train_df, test_df = train_test_split(df, test_size=0.2, stratify=df['Success'], random_state=42)",
        "print(f'Train set shape: {train_df.shape}')",
        "print(f'Test set shape: {test_df.shape}')",
        "",
        "# Save files",
        "train_df.to_csv('../data/cleaned_train.csv', index=False)",
        "test_df.to_csv('../data/cleaned_test.csv', index=False)",
        "print('Saved preprocessed files to /data')"
    ])
]

# --- Notebook 3: 03_model_training.ipynb ---
nb3_cells = [
    md_cell([
        "# Zomato Restaurant Success Prediction - Part 3: Model Training and Evaluation",
        "",
        "In this notebook, we load the preprocessed training and testing data, perform one-hot encoding, train a baseline Logistic Regression model and a main Random Forest Classifier model, evaluate both, and save the outputs."
    ]),
    code_cell([
        "import pandas as pd",
        "import numpy as np",
        "import matplotlib.pyplot as plt",
        "import seaborn as sns",
        "import json",
        "import joblib",
        "import os",
        "from sklearn.linear_model import LogisticRegression",
        "from sklearn.ensemble import RandomForestClassifier",
        "from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix",
        "",
        "sns.set_theme(style='whitegrid')",
        "plt.rcParams['figure.figsize'] = (10, 6)"
    ]),
    md_cell([
        "## 1. Load Data",
        "Load the cleaned train and test datasets from `/data`."
    ]),
    code_cell([
        "train_df = pd.read_csv('../data/cleaned_train.csv')",
        "test_df = pd.read_csv('../data/cleaned_test.csv')",
        "print(f'Train shape: {train_df.shape}')",
        "print(f'Test shape: {test_df.shape}')"
    ]),
    md_cell([
        "## 2. Features and Target Preparation",
        "Extract feature columns and dummy encode categoricals, aligning columns between train and test datasets."
    ]),
    code_cell([
        "features_raw = [",
        "    'approx_cost(for two people)', 'votes', 'online_order', ",
        "    'table_booking', 'Popularity_Score', 'Cost_Category', 'Restaurant_Type_Grouped'",
        "]",
        "",
        "X_train_raw = train_df[features_raw]",
        "X_test_raw = test_df[features_raw]",
        "",
        "y_train = train_df['Success']",
        "y_test = test_df['Success']",
        "",
        "# One-hot encode categoricals",
        "X_train = pd.get_dummies(X_train_raw, columns=['Cost_Category', 'Restaurant_Type_Grouped'])",
        "X_test = pd.get_dummies(X_test_raw, columns=['Cost_Category', 'Restaurant_Type_Grouped'])",
        "",
        "# Align columns to match order and handle any differences",
        "X_train, X_test = X_train.align(X_test, join='left', axis=1, fill_value=0)",
        "print('Feature columns for model:')",
        "print(X_train.columns.tolist())"
    ]),
    md_cell([
        "## 3. Train Models",
        "Train baseline Logistic Regression and main Random Forest models."
    ]),
    code_cell([
        "# Baseline: Logistic Regression",
        "lr_model = LogisticRegression(max_iter=1000, random_state=42)",
        "lr_model.fit(X_train, y_train)",
        "",
        "# Main model: Random Forest",
        "rf_model = RandomForestClassifier(n_estimators=100, random_state=42)",
        "rf_model.fit(X_train, y_train)",
        "",
        "print('Models trained successfully')"
    ]),
    md_cell([
        "## 4. Evaluate Models",
        "Calculate accuracy, precision, recall, and F1-score for both models."
    ]),
    code_cell([
        "y_pred_lr = lr_model.predict(X_test)",
        "y_pred_rf = rf_model.predict(X_test)",
        "",
        "def get_metrics(y_true, y_pred):",
        "    return {",
        "        'accuracy': float(accuracy_score(y_true, y_pred)),",
        "        'precision': float(precision_score(y_true, y_pred)),",
        "        'recall': float(recall_score(y_true, y_pred)),",
        "        'f1_score': float(f1_score(y_true, y_pred))",
        "    }",
        "",
        "lr_metrics = get_metrics(y_test, y_pred_lr)",
        "rf_metrics = get_metrics(y_test, y_pred_rf)",
        "",
        "comparison_df = pd.DataFrame([lr_metrics, rf_metrics], index=['Logistic Regression (Baseline)', 'Random Forest (Main)'])",
        "print('Side-by-Side Model Evaluation:')",
        "print(comparison_df)"
    ]),
    md_cell([
        "## 5. Save Confusion Matrix Heatmap",
        "Generate and save the confusion matrix heatmap for the Random Forest model to `/outputs`."
    ]),
    code_cell([
        "cm = confusion_matrix(y_test, y_pred_rf)",
        "plt.figure(figsize=(6, 5))",
        "sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Not Successful', 'Successful'], yticklabels=['Not Successful', 'Successful'])",
        "plt.title('Random Forest Confusion Matrix')",
        "plt.ylabel('Actual Label')",
        "plt.xlabel('Predicted Label')",
        "plt.tight_layout()",
        "os.makedirs('../outputs', exist_ok=True)",
        "plt.savefig('../outputs/confusion_matrix.png')",
        "plt.show()"
    ]),
    md_cell([
        "## 6. Save Feature Importance Bar Chart",
        "Generate and save the feature importance chart from the Random Forest model."
    ]),
    code_cell([
        "importances = rf_model.feature_importances_",
        "feat_importances = pd.Series(importances, index=X_train.columns).sort_values(ascending=False)",
        "",
        "plt.figure()",
        "sns.barplot(x=feat_importances.values, y=feat_importances.index, palette='mako')",
        "plt.title('Random Forest Feature Importances')",
        "plt.xlabel('Importance Score')",
        "plt.ylabel('Feature')",
        "plt.tight_layout()",
        "plt.savefig('../outputs/feature_importances.png')",
        "plt.show()"
    ]),
    md_cell([
        "## 7. Save Models and Metadata",
        "Save the models via `joblib` and metrics along with column order to `/outputs/metrics.json`."
    ]),
    code_cell([
        "# Save models",
        "joblib.dump(lr_model, '../outputs/logistic_regression_model.joblib')",
        "joblib.dump(rf_model, '../outputs/random_forest_model.joblib')",
        "",
        "# Save metadata",
        "feature_cols = X_train.columns.tolist()",
        "median_rate = float(train_df['rate'].median())",
        "",
        "metrics_data = {",
        "    'logistic_regression': lr_metrics,",
        "    'random_forest': rf_metrics,",
        "    'feature_columns': feature_cols,",
        "    'median_rate': median_rate",
        "}",
        "",
        "with open('../outputs/metrics.json', 'w') as f:",
        "    json.dump(metrics_data, f, indent=4)",
        "",
        "print('Saved models, feature columns, and metrics to /outputs')"
    ])
]

# Generate the notebooks
if __name__ == '__main__':
    create_notebook('c:\\Users\\ADMIN\\OneDrive\\Desktop\\zomat\\notebooks\\01_eda.ipynb', nb1_cells)
    create_notebook('c:\\Users\\ADMIN\\OneDrive\\Desktop\\zomat\\notebooks\\02_preprocessing_feature_engineering.ipynb', nb2_cells)
    create_notebook('c:\\Users\\ADMIN\\OneDrive\\Desktop\\zomat\\notebooks\\03_model_training.ipynb', nb3_cells)
