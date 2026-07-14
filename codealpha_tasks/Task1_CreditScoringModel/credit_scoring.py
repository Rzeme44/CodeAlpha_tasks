"""
CodeAlpha - Machine Learning Internship
Task 1: Credit Scoring Model
-----------------------------------------
Objective: Predict an individual's creditworthiness (good/bad credit risk)
using financial history features.

Approach: Logistic Regression, Decision Tree, and Random Forest classifiers
are trained and compared using Precision, Recall, F1-Score, and ROC-AUC.

Dataset: A realistic synthetic financial dataset is generated (income, debts,
payment history, credit utilization, etc.) since it mirrors real-world credit
bureau data without any privacy/licensing issues. You can swap in a real
dataset (e.g. Kaggle "Give Me Some Credit" or German Credit Data) by loading
it into `df` in the same column format used below.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report
)

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# ---------------------------------------------------------
# 1. Create / Load Dataset
# ---------------------------------------------------------
def generate_credit_dataset(n_samples=2000):
    """Generates a synthetic but realistic credit scoring dataset."""
    age = np.random.randint(21, 65, n_samples)
    annual_income = np.random.normal(55000, 20000, n_samples).clip(15000, 200000)
    monthly_debt = np.random.normal(1200, 600, n_samples).clip(0, 6000)
    credit_utilization = np.random.beta(2, 5, n_samples)  # 0 to 1
    num_credit_lines = np.random.randint(1, 15, n_samples)
    late_payments_last_2yrs = np.random.poisson(1.0, n_samples)
    years_credit_history = np.random.randint(1, 30, n_samples)
    loan_amount_requested = np.random.normal(15000, 8000, n_samples).clip(1000, 60000)

    debt_to_income = (monthly_debt * 12) / annual_income

    # Construct a "risk score" that realistically determines default probability
    risk_score = (
        0.9 * debt_to_income
        + 1.4 * credit_utilization
        + 0.35 * late_payments_last_2yrs
        - 0.02 * years_credit_history
        - 0.00002 * annual_income
        + 0.05 * (loan_amount_requested / (annual_income + 1))
        + np.random.normal(0, 0.3, n_samples)
    )

    threshold = np.percentile(risk_score, 70)  # ~30% default rate
    default = (risk_score > threshold).astype(int)  # 1 = bad credit risk

    df = pd.DataFrame({
        "age": age,
        "annual_income": annual_income.round(2),
        "monthly_debt": monthly_debt.round(2),
        "credit_utilization": credit_utilization.round(3),
        "num_credit_lines": num_credit_lines,
        "late_payments_last_2yrs": late_payments_last_2yrs,
        "years_credit_history": years_credit_history,
        "loan_amount_requested": loan_amount_requested.round(2),
        "debt_to_income_ratio": debt_to_income.round(3),
        "default": default  # target: 1 = high credit risk, 0 = creditworthy
    })
    return df


def main():
    df = generate_credit_dataset(2000)
    print("Dataset shape:", df.shape)
    print("\nClass balance (0=good credit, 1=bad credit risk):")
    print(df["default"].value_counts(normalize=True).round(3))
    df.to_csv("credit_data.csv", index=False)

    # -------------------------------------------------------
    # 2. Feature Engineering / Train-Test Split
    # -------------------------------------------------------
    X = df.drop(columns=["default"])
    y = df["default"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # -------------------------------------------------------
    # 3. Train Models
    # -------------------------------------------------------
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=8, random_state=RANDOM_STATE),
    }

    results = []
    plt.figure(figsize=(7, 6))

    for name, model in models.items():
        if name == "Logistic Regression":
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
            y_proba = model.predict_proba(X_test_scaled)[:, 1]
        else:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            y_proba = model.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_proba)

        results.append([name, acc, prec, rec, f1, auc])

        fpr, tpr, _ = roc_curve(y_test, y_proba)
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")

        print(f"\n=== {name} ===")
        print(classification_report(y_test, y_pred, target_names=["Good Credit", "Bad Credit Risk"]))

    plt.plot([0, 1], [0, 1], "k--", label="Random Guess")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve - Credit Scoring Models")
    plt.legend()
    plt.tight_layout()
    plt.savefig("roc_curve.png", dpi=150)
    plt.close()

    # -------------------------------------------------------
    # 4. Results Summary
    # -------------------------------------------------------
    results_df = pd.DataFrame(results, columns=["Model", "Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"])
    results_df = results_df.sort_values("ROC-AUC", ascending=False)
    print("\n=== Model Comparison ===")
    print(results_df.to_string(index=False))
    results_df.to_csv("model_comparison_results.csv", index=False)

    # Confusion matrix for the best model
    best_model_name = results_df.iloc[0]["Model"]
    best_model = models[best_model_name]
    X_eval = X_test_scaled if best_model_name == "Logistic Regression" else X_test
    cm = confusion_matrix(y_test, best_model.predict(X_eval))

    plt.figure(figsize=(5, 4))
    plt.imshow(cm, cmap="Blues")
    plt.title(f"Confusion Matrix - {best_model_name}")
    plt.colorbar()
    plt.xticks([0, 1], ["Good Credit", "Bad Credit Risk"])
    plt.yticks([0, 1], ["Good Credit", "Bad Credit Risk"])
    for i in range(2):
        for j in range(2):
            plt.text(j, i, cm[i, j], ha="center", va="center", color="black")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)
    plt.close()

    print(f"\nBest performing model: {best_model_name}")
    print("Saved: credit_data.csv, roc_curve.png, confusion_matrix.png, model_comparison_results.csv")


if __name__ == "__main__":
    main()
