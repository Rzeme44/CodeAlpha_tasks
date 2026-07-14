# Task 1: Credit Scoring Model

## Objective
Predict an individual's creditworthiness (good credit vs. bad credit risk) using financial history data.

## Approach
- **Algorithms:** Logistic Regression, Decision Tree, Random Forest
- **Feature Engineering:** debt-to-income ratio, credit utilization, payment history, credit line count
- **Evaluation Metrics:** Precision, Recall, F1-Score, ROC-AUC

## Dataset
A synthetic but realistic financial dataset is generated in-script (`generate_credit_dataset`) with features like income, monthly debt, credit utilization, late payments, and credit history length — mirroring real credit bureau data. Swap in a real dataset (e.g. Kaggle "Give Me Some Credit" or the German Credit dataset) by loading it into the `df` variable using the same column names.

## How to Run
```bash
pip install -r ../requirements.txt
python credit_scoring.py
```

## Outputs
- `credit_data.csv` — generated dataset
- `roc_curve.png` — ROC curves comparing all 3 models
- `confusion_matrix.png` — confusion matrix for the best model
- `model_comparison_results.csv` — metrics table for all models

## Results Summary
Logistic Regression was the best performer with ~92% accuracy and ROC-AUC of 0.97, followed closely by Random Forest and Decision Tree.
