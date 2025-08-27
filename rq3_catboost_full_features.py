
# RQ3 Full Feature CatBoost Model - Digital Health Literacy Dissertation

import pandas as pd
import matplotlib.pyplot as plt
from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score

# Load dataset
df = pd.read_csv("hse_2021_cleaned.csv")  # Replace with correct path if needed

# Create binary target variable
df['barrier_target'] = df['docwhyyr'].notna().astype(int)

# Feature groups
tool_use_cols = [col for col in df.columns if col.startswith("thcouse")]
support_cols = [col for col in df.columns if col.startswith("helpn")]
health_cols = [col for col in df.columns if "limit" in col.lower() or "disab" in col.lower()]
ses_edu_cols = [col for col in df.columns if any(key in col.lower() for key in ["income", "qual", "educ", "nssec", "tenure"])]
demo_cols = [col for col in df.columns if any(key in col.lower() for key in ["age", "sex", "ethnic", "ethgrp"])]

# Combine features
selected_features = list(set(tool_use_cols + support_cols + health_cols + ses_edu_cols + demo_cols))
X = df[selected_features].copy()
y = df['barrier_target']

# Detect categorical columns
categorical_cols = [col for col in X.columns if X[col].dtype == 'object' or X[col].nunique() < 10]
for col in categorical_cols:
    X[col] = X[col].astype(str)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, stratify=y, test_size=0.2, random_state=42
)

# CatBoost Pool
train_pool = Pool(X_train, y_train, cat_features=categorical_cols)
test_pool = Pool(X_test, y_test, cat_features=categorical_cols)

# Train model
cat_model = CatBoostClassifier(
    iterations=200,
    depth=6,
    learning_rate=0.05,
    loss_function='Logloss',
    eval_metric='AUC',
    early_stopping_rounds=20,
    verbose=50,
    random_seed=42
)
cat_model.fit(train_pool, eval_set=test_pool)

# Evaluate model
y_pred = cat_model.predict(X_test)
y_prob = cat_model.predict_proba(X_test)[:, 1]
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))
print(f"AUC Score: {roc_auc_score(y_test, y_prob):.3f}")

# Feature importance plot
importances = cat_model.get_feature_importance(train_pool)
feature_names = X.columns
fi = pd.Series(importances, index=feature_names).sort_values(ascending=True)

plt.figure(figsize=(10, 12))
fi.plot(kind='barh')
plt.title("CatBoost Feature Importance - Full Feature RQ3 Model")
plt.xlabel("Importance Score")
plt.tight_layout()
plt.savefig("catboost_full_feature_importance.png")
plt.show()
