
# RQ3 Modeling Script - Digital Health Literacy Dissertation (Minimal Working Version)

import pandas as pd
import matplotlib.pyplot as plt
from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score

# Step 1: Load cleaned HSE 2021 dataset
df = pd.read_csv("hse_2021_cleaned.csv")  # Ensure this path is correct in your local setup

# Step 2: Create binary target variable
df['barrier_target'] = df['docwhyyr'].notna().astype(int)

# Step 3: Select minimal working features for fast, interpretable model
features = ['thcouse11', 'helpn01', 'sex', 'age16g5', 'hhinc3']
X = df[features].copy()
y = df['barrier_target']

# Step 4: Convert categorical columns to strings (for CatBoost compatibility)
categorical_cols = [col for col in X.columns if X[col].dtype == 'object' or X[col].nunique() < 10]
for col in categorical_cols:
    X[col] = X[col].astype(str)

# Step 5: Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, stratify=y, test_size=0.2, random_state=42
)

# Step 6: Create CatBoost Pool objects
train_pool = Pool(X_train, y_train, cat_features=categorical_cols)
test_pool = Pool(X_test, y_test, cat_features=categorical_cols)

# Step 7: Train CatBoost model
cat_model = CatBoostClassifier(
    iterations=100,
    depth=4,
    learning_rate=0.1,
    loss_function='Logloss',
    eval_metric='AUC',
    early_stopping_rounds=10,
    verbose=50,
    random_seed=42
)
cat_model.fit(train_pool, eval_set=test_pool)

# Step 8: Evaluate model
y_pred = cat_model.predict(X_test)
y_prob = cat_model.predict_proba(X_test)[:, 1]
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))
print(f"AUC Score: {roc_auc_score(y_test, y_prob):.3f}")

# Step 9: Plot feature importances
importances = cat_model.get_feature_importance(train_pool)
plt.figure(figsize=(8, 5))
plt.barh(X.columns, importances)
plt.xlabel("Importance Score")
plt.title("CatBoost Feature Importance - RQ3 Model")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()
