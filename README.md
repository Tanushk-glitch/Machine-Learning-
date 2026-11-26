# Machine-Learning-

# Telco Customer Churn Prediction

A beginner-friendly end-to-end machine learning project that predicts whether a telecom customer will churn (leave the company), built with Python and scikit-learn.

## Problem
Acquiring a new customer costs more than keeping an existing one. This project identifies customers likely to churn so the company can target them with retention offers.

## Dataset
IBM Telco Customer Churn dataset (Kaggle): 7,043 customers, 21 columns covering demographics, services, contract, billing and churn status.
Churn rate: **26.5%** (imbalanced).

## Approach
1. **Data cleaning**: `TotalCharges` had hidden blank values stored as text; converted to numeric and removed 11 rows (all new customers with tenure = 0).
2. **EDA**: churn distribution, contract type, payment method, tenure, monthly charges.
3. **Preprocessing**: `ColumnTransformer` with `StandardScaler` (numeric) and `OneHotEncoder` (categorical).
4. **Model**: Logistic Regression inside a scikit-learn `Pipeline` (no data leakage).
5. **Split**: 80/20 stratified train-test split.
6. **Evaluation**: accuracy, precision/recall, confusion matrix, ROC curve, top churn drivers.

## Key findings
- Month-to-month contracts churn at **42.7%** vs **2.8%** for two-year contracts.
- Electronic check users churn at **45.3%**, versus roughly 15-19% for other payment methods.
- Churned customers have much shorter tenure (about 18 vs 38 months on average) and higher monthly charges (about $74 vs $61).

## Results
| Metric | Value |
|---|---|
| Accuracy | 80.5% (baseline: 73.5%) |
| Churn precision | 0.65 |
| Churn recall | 0.57 |
| ROC-AUC | add from notebook |

Accuracy looks good, but the model still misses about 43% of actual churners. Improving recall is the main next step.

## Business recommendation
Offer discounts or upgrades to move month-to-month customers onto annual contracts and auto-pay.

## Tech stack
Python, pandas, NumPy, matplotlib, scikit-learn, Jupyter Notebook

## How to run
```bash
git clone https://github.com/<your-username>/telco-customer-churn-prediction.git
cd telco-customer-churn-prediction
pip install -r requirements.txt
jupyter notebook telco_churn_with_graphs.ipynb
```
Download the dataset from Kaggle and place `Telco-Customer-Churn.csv` in the project folder.

## Future improvements
- Handle class imbalance (class weights / SMOTE)
- Try Random Forest, XGBoost
- Hyperparameter tuning and cross-validation
- Deploy as a simple Streamlit app

## Author
Tanushk Baranwal, CSE (AI & Data Science)
