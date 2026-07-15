"""
CodeAlpha - Machine Learning Internship
Task 4: Disease Prediction from Medical Data
-----------------------------------------
Objective: Predict the likelihood of disease (breast cancer diagnosis:
malignant vs benign) based on structured medical features.

Approach: SVM, Logistic Regression, Random Forest, and XGBoost classifiers,
compared using standard classification metrics.

Dataset: scikit-learn's built-in Breast Cancer Wisconsin dataset (569
patients, 30 real-valued features derived from digitized images of breast
mass cell nuclei). Loads instantly, no internet required. The same
pipeline works for the Diabetes or Heart Disease (UCI) datasets - just
change the data-loading section.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report
)

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)


def main():
    # -------------------------------------------------------
    # 1. Load Dataset
    # -------------------------------------------------------
    data = load_breast_cancer()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = pd.Series(data.target, name="diagnosis")  # 0 = malignant, 1 = benign

    print("Dataset shape:", X.shape)
    print("Classes:", dict(zip(data.target_names, range(len(data.target_names)))))
    print("Class balance:\n", y.value_counts(normalize=True).round(3))

    full_df = X.copy()
    full_df["diagnosis"] = y
    full_df.to_csv("disease_data.csv", index=False)

    # -------------------------------------------------------
    # 2. Train-Test Split & Scaling
    # -------------------------------------------------------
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
        "Logistic Regression": LogisticRegression(max_iter=5000, random_state=RANDOM_STATE),
        "SVM (RBF Kernel)": SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=6, random_state=RANDOM_STATE),
        "XGBoost": XGBClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.1,
            eval_metric="logloss", random_state=RANDOM_STATE
        ),
    }

    results = []
    plt.figure(figsize=(7, 6))

    # Models that need scaled features vs raw features (tree models are scale-invariant)
    scaled_models = {"Logistic Regression", "SVM (RBF Kernel)"}

    for name, model in models.items():
        if name in scaled_models:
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
        print(classification_report(y_test, y_pred, target_names=data.target_names))

    plt.plot([0, 1], [0, 1], "k--", label="Random Guess")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve - Disease Prediction Models")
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

    # -------------------------------------------------------
    # 5. Feature Importance (Random Forest) & Confusion Matrix (best model)
    # -------------------------------------------------------
    rf_model = models["Random Forest"]
    importances = pd.Series(rf_model.feature_importances_, index=X.columns).sort_values(ascending=False)[:10]
    plt.figure(figsize=(8, 5))
    importances.plot(kind="barh")
    plt.gca().invert_yaxis()
    plt.title("Top 10 Important Features (Random Forest)")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig("feature_importance.png", dpi=150)
    plt.close()

    best_model_name = results_df.iloc[0]["Model"]
    best_model = models[best_model_name]
    X_eval = X_test_scaled if best_model_name in scaled_models else X_test
    cm = confusion_matrix(y_test, best_model.predict(X_eval))

    plt.figure(figsize=(5, 4))
    plt.imshow(cm, cmap="Blues")
    plt.title(f"Confusion Matrix - {best_model_name}")
    plt.colorbar()
    plt.xticks([0, 1], data.target_names)
    plt.yticks([0, 1], data.target_names)
    for i in range(2):
        for j in range(2):
            plt.text(j, i, cm[i, j], ha="center", va="center", color="black")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)
    plt.close()

    print(f"\nBest performing model: {best_model_name}")
    print("Saved: disease_data.csv, roc_curve.png, feature_importance.png, confusion_matrix.png, model_comparison_results.csv")


if __name__ == "__main__":
    main()
