# DataMiningApp
# Diabetes Prediction Using Machine Learning

A complete, reproducible data analysis, machine learning, and interactive Streamlit web application project that explores clinical and demographic records to predict diabetes risk and compare individual classifiers against ensemble methods.

## Team & Course Information

* **Course:** Data Mining / Data Analysis & Machine Learning

* **Team Members:** Farah Alaa El-Din Fathy, Dalal Mohamed Abdelrahman, Sarah Hassan Mohamed

* **Teaching Assistant / Instructor:** Eng. Fares Diab

* **Academic Level:** Fourth Year

* **GitHub Repository:** (https://github.com/DalalFarghaly/DataMiningApp/)`

## Project Overview

This repository implements an end-to-end data mining workflow on a real-world diabetes dataset (`diabetes_newDataSet1.csv`), covering data exploration, cleaning, outlier inspection, exploratory data analysis (EDA), multivariate analysis, preprocessing pipelines without data leakage, model training, ensemble learning comparison, evaluation (including Accuracy, Precision, Recall, F1-score, ROC-AUC, and PR-AUC), and an interactive Streamlit web application.

## Dataset Summary

| Attribute | Value | 
| ----- | ----- | 
| Source file | `diabetes_newDataSet1.csv` | 
| Raw dimensions | 50,000 rows x 14 columns | 
| Cleaned dimensions | 48,969 rows x 13 columns | 
| Exact duplicates removed | 1,031 rows | 
| Target column | `diabetes` (0 = No Diabetes, 1 = Diabetes) | 
| Class distribution (raw) | 91.36% negative (45,680) / 8.64% positive (4,320) | 
| Missing values before cleaning | 17,836 in `ever_smoker` (matching `"No Info"` in `smoking_history`) | 

### Derived Columns Documentation

Five derived columns are present in `diabetes_newDataSet1.csv`:

| Derived Column | Derivation / Observed Ranges | 
| ----- | ----- | 
| `bmi_category` | `underweight` (10.01–18.49), `normal` (18.50–24.99), `overweight` (25.00–29.99), `obese_1` (30.00–34.99), `obese_2_plus` (35.00–88.72) | 
| `hba1c_category` | `normal` (3.5–5.0), `prediabetes` (5.7–6.2), `diabetes_range` (6.5–9.0) | 
| `glucose_category` | `normal` (80.0–90.0), `impaired` (100.0), `elevated` (126.0–160.0), `very_high` (200.0–300.0) | 
| `cardiometabolic_burden` | Exact sum: `hypertension + heart_disease + (bmi >= 30)` (score 0–3; diabetes rate rises from 4.0% at 0 to 45.4% at 3) | 
| `ever_smoker` | `0.0` for `never`, `1.0` for `{current, ever, former, not current}`, `NaN` for `"No Info"` (17,836 rows) — dropped during cleaning as redundant with `smoking_history` | 

### Data Quality Notes: `age` & `smoking_history`

* **`age` distribution & outliers:** Ranges from **0.08 years** (fractional infant age, \~1 month) to **80.0 years** (Q1 = 24.0, Q3 = 59.0, IQR = 35.0, bounds = `[-28.5, 111.5]`), yielding **0 IQR outliers**. Fractional infant ages were noted rather than deleted because they are valid clinical entries.

* **`smoking_history` overlapping categories:** The labels `former`, `not current`, and `ever` overlap conceptually (all describe non-current prior smoking without mutually exclusive time boundaries), while `"No Info"` accounts for 17,836 raw records (35.7%).

## Consistent Repository Structure

```
diabetes-prediction-project/
├── Diabetes_Prediction_Project_English.ipynb   # Full analysis, EDA, modeling & evaluation notebook
├── app3.py                                     # Dynamic, dataset-independent Streamlit web app
├── diabetes_newDataSet1.csv                    # Original dataset
├── ProjectDocumentation.pdf                    # Formal PDF project report (13 pages, with live app screenshots)
├── Diabetes_Prediction_Presentation.pptx       # Presentation slides (18 slides, watermark-free, with live app screenshots)
├── README.md                                   # Project overview and run instructions
└── requirements.txt                            # Python dependencies

```

## Installation

```
git clone <your-actual-github-repo-url>
cd diabetes-prediction-project
python -m venv .venv
# Windows: .venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

```

## How to Run

### 1. Run the Jupyter Notebook

```
jupyter notebook Diabetes_Prediction_Project_English.ipynb

```

Execute all cells in order (**Run -> Run All**). Ensure `diabetes_newDataSet1.csv` is in the same directory as the notebook.

### 2. Run the Streamlit Web Application

```
streamlit run "app .py"

```

## Streamlit Web Application Features (`app .py`)

The application is organized into **7 interactive tabs** and works dynamically with any **CSV or Excel (`.xlsx`/`.xls`)** dataset:

1. **Dashboard:** KPIs (rows, columns, missing cells, duplicates), head/tail/custom preview, schema, descriptive stats, and an **Automatic Data Quality Report** (downloadable `.md`).

2. **Data Cleaning:** Type normalization, text casing/whitespace trimming, missing-value imputation (mean/median/mode with explicit Apply button), column/row drops, duplicate removal, and **IQR & Z-Score outlier detection**.

3. **EDA:** Group-by aggregations, correlation matrix + heatmap, categorical frequency tables, and **multivariate heatmap** (2 categories × numeric target).

4. **Visualization:** Interactive builder (Histogram, Bar, Pie, Box, Scatter, Line, Count, Heatmap) with optional filtering and **PNG chart export**.

5. **Preprocessing:** Optional manual encoding (`One-Hot` / `Label`), scaling (`StandardScaler` / `MinMaxScaler`), and **custom feature engineering** (threshold flag, quantile bins, sum/ratio).

6. **ML & Ensemble:** Leak-free `Pipeline` / `ImbPipeline` (`SMOTEENN` optional), **scaler selector (`StandardScaler` + `f_classif` matching notebook, or `MinMaxScaler` + `chi2`)**, model multiselect, optional sampling for fast live demos, `GridSearchCV`, `Soft Voting Ensemble`, **PR-AUC**, **ROC Curves**, and **Confusion Matrix**.

7. **Predict & Export:** Single-record prediction form, batch prediction upload (CSV/Excel), and download buttons for cleaned CSV/Excel, evaluation CSV, and trained `.joblib` model.

## Preprocessing & Scaler Alignment

* **Notebook (`Diabetes_Prediction_Project_English.ipynb`):** Stratified 80/20 split (`random_state=42`) with `ColumnTransformer` using `SimpleImputer(median)` + **`StandardScaler`** for numerical features and `SimpleImputer(most_frequent)` + `OneHotEncoder(handle_unknown="ignore")` for categorical features.

* **Streamlit App (`app .py`):** Offers **both** `StandardScaler` (paired with `SelectKBest(f_classif)`, matching the notebook) and `MinMaxScaler` (paired with `SelectKBest(chi2)` because chi-square requires non-negative values).

## Model Evaluation Comparison (Held-Out Test Set)

| Model | Type | Accuracy | Precision | Recall | F1-score | ROC-AUC | PR-AUC | 
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | 
| **Random Forest (Bagging)** | Ensemble | 0.958 | 0.749 | 0.783 | **0.766** | 0.974 | 0.875 | 
| K-Nearest Neighbors | Individual | **0.959** | **0.901** | 0.604 | 0.723 | 0.923 | 0.784 | 
| Decision Tree | Individual | 0.920 | 0.530 | 0.833 | 0.648 | 0.905 | 0.788 | 
| Gradient Boosting (Boosting) | Ensemble | 0.889 | 0.439 | **0.921** | 0.595 | **0.977** | **0.882** | 
| Logistic Regression | Individual | 0.886 | 0.427 | 0.873 | 0.573 | 0.961 | 0.815 | 

**Selected model:** `Random Forest (Bagging)` achieved the highest **F1-score (0.766)**, offering the best balance between Precision (0.749) and Recall (0.783) under severe class imbalance (8.64% positive). `Gradient Boosting` achieved the highest sensitivity (**Recall 0.921**, **ROC-AUC 0.977**, **PR-AUC 0.882**).

### Live Streamlit App Evaluation (Encoded 29-Feature Input)

Running Tab 6 inside the live Streamlit studio on the preprocessed 29-column encoded dataset produced the following comparison (consistent with `ProjectDocumentation.pdf` p. 12 and Slide 16 of `Diabetes_Prediction_Presentation.pptx`):

| Model (Live App Run) | Accuracy | Precision | Recall | F1-score | ROC-AUC | PR-AUC | 
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | 
| **Gradient Boosting (Boosting)** | **0.9710** | **0.9849** | 0.6813 | **0.8055** | **0.9774** | **0.8825** | 
| Voting Ensemble (Soft) | 0.9680 | 0.9009 | 0.7161 | 0.7979 | 0.9725 | 0.8677 | 
| Random Forest (Bagging) | 0.9538 | 0.7286 | 0.7590 | 0.7435 | 0.9625 | 0.8415 | 
| Decision Tree | 0.9504 | 0.7116 | 0.7346 | 0.7229 | 0.8540 | 0.5624 | 
| Logistic Regression | 0.8804 | 0.4171 | **0.8980** | 0.5696 | 0.9645 | — | 

## Verification & Testing on a New Dataset

* **Live Streamlit App Run (Diabetes Dataset):** All core tabs (Dashboard, Data Cleaning, EDA, Visualization, Preprocessing, and ML & Ensemble) were executed locally at `localhost:8501` on the preprocessed `48,969 × 29` dataset. Cropped screenshots are embedded directly in `ProjectDocumentation.pdf` (pp. 11–12) and `Diabetes_Prediction_Presentation.pptx` (Slides 14–16).

* **Dynamic Unseen Excel Verification:** The same `app .py` application successfully loaded an unseen Excel file (`Lab1_S...TUDENT.xlsx`, `527 rows × 6 columns`) with zero code edits, automatically rendering its column schema, descriptive statistics (`mean`, `median`, `std`, `min`, `max`, `skew`, `mode`), and Automatic Data Quality Report.

* **Notebook Generalization Check:** Section 14 of `Diabetes_Prediction_Project_English.ipynb` provides a ready-to-run Iris generalization check demonstrating the preprocessing and modeling pipeline on a separate dataset.

## Limitations & Future Work

* **Default decision threshold (0.5):** Tuning thresholds on validation data can improve Precision–Recall trade-offs for Gradient Boosting and Logistic Regression.

* **Incomplete smoking history:** \~35% of records are labeled `"No Info"` in `smoking_history`, and categories `former`, `not current`, and `ever` overlap.

* **Partial hyperparameter tuning:** In the notebook, only `Decision Tree` was tuned via `GridSearchCV`; extending tuning to `Random Forest` and `Gradient Boosting` may improve generalization.

* **External clinical validation:** Model evaluation should be repeated on independent hospital cohorts before any real-world deployment.

## Disclaimer

This project is strictly for educational and analytical purposes. Model predictions and probability scores are statistical outputs and are not medical diagnoses.
