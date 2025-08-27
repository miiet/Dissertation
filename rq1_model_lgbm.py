import pandas as pd
import lightgbm as lgb
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report
import shap
import matplotlib.pyplot as plt
from pathlib import Path
import joblib

# -------------------------------
# 1) Paths (adjust for your setup)
# -------------------------------
OUT_DIR = Path("C:/Users/hp/Documents/HSE_Data_Cleaning/ml_ready")  # Change to your save folder
X_train_path = OUT_DIR / "X_train.csv"
X_test_path = OUT_DIR / "X_test.csv"
y_train_path = OUT_DIR / "y_train.csv"
y_test_path = OUT_DIR / "y_test.csv"
preprocess_path = OUT_DIR / "preprocess.joblib"

# -------------------------------
# 2) Load data
# -------------------------------
X_train = pd.read_csv(X_train_path)
X_test = pd.read_csv(X_test_path)
y_train = pd.read_csv(y_train_path).values.ravel()
y_test = pd.read_csv(y_test_path).values.ravel()

print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")

# -------------------------------
# 3) Train LightGBM model
# -------------------------------
lgbm = lgb.LGBMClassifier(
    boosting_type="gbdt",
    objective="binary",
    metric="binary_logloss",
    n_estimators=500,
    learning_rate=0.05,
    num_leaves=31,
    random_state=42,
    class_weight="balanced"
)

lgbm.fit(X_train, y_train)

# -------------------------------
# 4) Predictions and evaluation
# -------------------------------
y_pred = lgbm.predict(X_test)
y_pred_proba = lgbm.predict_proba(X_test)[:, 1]

print("\n--- Classification Report ---")
print(classification_report(y_test, y_pred))
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print(f"Precision: {precision_score(y_test, y_pred):.4f}")
print(f"Recall: {recall_score(y_test, y_pred):.4f}")
print(f"F1 Score: {f1_score(y_test, y_pred):.4f}")
print(f"ROC-AUC: {roc_auc_score(y_test, y_pred_proba):.4f}")

# -------------------------------
# 5) SHAP Interpretation
# -------------------------------
explainer = shap.TreeExplainer(lgbm)
shap_values = explainer.shap_values(X_train)

# Feature importance summary plot
plt.title("SHAP Feature Importance (Summary)")
shap.summary_plot(shap_values, X_train, plot_type="bar", show=False)
plt.savefig(OUT_DIR / "shap_summary_bar.png", bbox_inches="tight")
plt.close()

# Detailed SHAP summary
shap.summary_plot(shap_values, X_train, show=False)
plt.savefig(OUT_DIR / "shap_summary_detailed.png", bbox_inches="tight")
plt.close()

print(f"\nSHAP plots saved to: {OUT_DIR}")

# -------------------------------
# 6) Save the trained model
# -------------------------------
joblib.dump(lgbm, OUT_DIR / "lightgbm_model.joblib")
print(f"Model saved to: {OUT_DIR / 'lightgbm_model.joblib'}")
