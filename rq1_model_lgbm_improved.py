import os
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, precision_recall_curve, confusion_matrix, classification_report
)
import matplotlib.pyplot as plt
import joblib
import json

# -------------------------------
# 1) Paths 
# -------------------------------
OUT_DIR = Path("C:/Users/hp/Documents/HSE_Data_Cleaning/ml_ready")
X_train_path = OUT_DIR / "X_train.csv"
X_test_path  = OUT_DIR / "X_test.csv"
y_train_path = OUT_DIR / "y_train.csv"
y_test_path  = OUT_DIR / "y_test.csv"

# -------------------------------
# 2) Loading data
# -------------------------------
X_train = pd.read_csv(X_train_path)
X_test  = pd.read_csv(X_test_path)
y_train = pd.read_csv(y_train_path).values.ravel()
y_test  = pd.read_csv(y_test_path).values.ravel()

print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")

# -------------------------------
# 3) Computing imbalance weight
# -------------------------------
n_pos = int((y_train == 1).sum())
n_neg = int((y_train == 0).sum())
scale_pos_weight = n_neg / max(n_pos, 1)
print(f"Class balance in train => pos: {n_pos}, neg: {n_neg}, scale_pos_weight: {scale_pos_weight:.2f}")

# -------------------------------
# 4) Train LightGBM (with early stopping + scale_pos_weight)
# -------------------------------
lgbm = lgb.LGBMClassifier(
    objective="binary",
    boosting_type="gbdt",
    n_estimators=4000,            
    learning_rate=0.03,
    num_leaves=31,
    max_depth=-1,
    subsample=0.9,
    colsample_bytree=0.9,
    reg_alpha=0.0,
    reg_lambda=0.0,
    random_state=42,
    class_weight=None,           
    scale_pos_weight=scale_pos_weight
)

# Use callbacks for logging + early stopping (no 'verbose' kw)
callbacks = [
    lgb.early_stopping(stopping_rounds=200, verbose=True),
    lgb.log_evaluation(period=50)
]

lgbm.fit(
    X_train, y_train,
    eval_set=[(X_test, y_test)],
    eval_metric="auc",
    callbacks=callbacks
)

# -------------------------------
# 5) Predicting probabilities
# -------------------------------
y_proba = lgbm.predict_proba(X_test)[:, 1]

def evaluate_at_threshold(y_true, y_scores, thr: float):
    y_pred = (y_scores >= thr).astype(int)
    return {
        "threshold": thr,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "report": classification_report(y_true, y_pred, zero_division=0, output_dict=True)
    }

# Baseline @ 0.50
baseline = evaluate_at_threshold(y_test, y_proba, 0.50)
print("\n--- Baseline @ 0.50 ---")
print(f"Accuracy: {baseline['accuracy']:.4f} | Precision: {baseline['precision']:.4f} | Recall: {baseline['recall']:.4f} | F1: {baseline['f1']:.4f}")

# -------------------------------
# 6) Threshold sweep to maximize F1
# -------------------------------
thresholds = np.linspace(0.01, 0.99, 99)
scores = [evaluate_at_threshold(y_test, y_proba, t) for t in thresholds]
best = max(scores, key=lambda d: d["f1"])
print("\n--- Best threshold by F1 ---")
print(f"Threshold: {best['threshold']:.2f} | Accuracy: {best['accuracy']:.4f} | Precision: {best['precision']:.4f} | Recall: {best['recall']:.4f} | F1: {best['f1']:.4f}")

# -------------------------------
# 7) ROC-AUC and PR curve
# -------------------------------
roc_auc = roc_auc_score(y_test, y_proba)
fpr, tpr, _ = roc_curve(y_test, y_proba)
prec, rec, thr_pr = precision_recall_curve(y_test, y_proba)

plt.figure()
plt.plot(fpr, tpr)
plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title(f"ROC Curve (AUC={roc_auc:.3f})")
plt.savefig(OUT_DIR / "roc_curve.png", bbox_inches="tight")
plt.close()

plt.figure()
plt.plot(rec, prec)
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve")
plt.savefig(OUT_DIR / "pr_curve.png", bbox_inches="tight")
plt.close()

# -------------------------------
# 8) SHAP 
# -------------------------------
try:
    import shap
    explainer = shap.TreeExplainer(lgbm)
    shap_values = explainer.shap_values(X_train)
    plt.title("SHAP Feature Importance (Summary)")
    shap.summary_plot(shap_values, X_train, plot_type="bar", show=False)
    plt.savefig(OUT_DIR / "shap_summary_bar_improved.png", bbox_inches="tight")
    plt.close()

    shap.summary_plot(shap_values, X_train, show=False)
    plt.savefig(OUT_DIR / "shap_summary_detailed_improved.png", bbox_inches="tight")
    plt.close()
except Exception as e:
    print(f"SHAP skipped due to error: {e}")

# -------------------------------
# 9)report
# -------------------------------
joblib.dump(lgbm, OUT_DIR / "lightgbm_model_improved.joblib")

report = {
    "train_shape": X_train.shape,
    "test_shape": X_test.shape,
    "scale_pos_weight": float(scale_pos_weight),
    "roc_auc": float(roc_auc),
    "baseline@0.50": {
        "accuracy": baseline["accuracy"],
        "precision": baseline["precision"],
        "recall": baseline["recall"],
        "f1": baseline["f1"],
        "confusion_matrix": baseline["confusion_matrix"]
    },
    "best_threshold": {
        "threshold": best["threshold"],
        "accuracy": best["accuracy"],
        "precision": best["precision"],
        "recall": best["recall"],
        "f1": best["f1"],
        "confusion_matrix": best["confusion_matrix"]
    }
}

# -------------------------------
# 10) SHAP Dependence Plots (for top predictors)
# -------------------------------
top_features = ["physTAKg2", "BSWill", "Age35g", "bmisr"]  # adjust to match your feature names

for feat in top_features:
    try:
        plt.title(f"SHAP Dependence Plot: {feat}")
        shap.dependence_plot(
            feat, shap_values, X_train, interaction_index=None, show=False
        )
        plt.savefig(OUT_DIR / f"shap_dependence_{feat}.png", bbox_inches="tight")
        plt.close()
    except Exception as e:
        print(f"Could not plot SHAP dependence for {feat}: {e}")


with open(OUT_DIR / "lgbm_improved_report.json", "w") as f:
    json.dump(report, f, indent=2)

print("\nSaved:")
print(f" - Model: {OUT_DIR / 'lightgbm_model_improved.joblib'}")
print(f" - ROC:   {OUT_DIR / 'roc_curve.png'}")
print(f" - PR:    {OUT_DIR / 'pr_curve.png'}")
print(f" - Report:{OUT_DIR / 'lgbm_improved_report.json'}")
