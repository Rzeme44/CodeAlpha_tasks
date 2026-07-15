# Task 4: Disease Prediction from Medical Data

## Objective
Predict the likelihood of disease based on structured patient/medical data.

## Approach
- **Algorithms:** Logistic Regression, SVM, Random Forest, XGBoost
- **Evaluation Metrics:** Precision, Recall, F1-Score, ROC-AUC
- Feature importance analysis to identify the strongest medical predictors.

## Dataset
scikit-learn's built-in **Breast Cancer Wisconsin** dataset — 569 patient records, 30 real-valued features computed from digitized images of breast mass cell nuclei (e.g. radius, texture, smoothness). Target: malignant vs. benign. Loads instantly offline. The same pipeline works for Heart Disease or Diabetes datasets (UCI ML Repository) by swapping the data-loading section.

## How to Run
```bash
pip install -r ../requirements.txt
python disease_prediction.py
```

## Outputs
- `disease_data.csv` — dataset used
- `roc_curve.png` — ROC curves comparing all 4 models
- `feature_importance.png` — top 10 predictive features (Random Forest)
- `confusion_matrix.png` — confusion matrix for the best model
- `model_comparison_results.csv` — metrics table for all models

## Results Summary
Logistic Regression and SVM both achieved ~98.2% accuracy and ROC-AUC of ~0.995, slightly outperforming Random Forest and XGBoost on this dataset.
