Project Overview

This repository accompanies my MSc Dissertation:
“Exploring Digital Health Literacy in the UK: Public Engagement, Comprehension, and Barriers to Online Health Information.”
The project investigates how people in England engage with digital health tools, the impact of this engagement on health and well-being, and the barriers faced by those who disengage. It draws on the Health Survey for England 2021 (HSE 2021) — the first nationally representative survey to include detailed measures of digital health tool usage and related outcomes.
To explore these themes, the dissertation was structured around three Research Questions (RQs):
RQ1: Which sociodemographic and health-related factors predict current engagement with digital health tools in England?
Methods: Logistic Regression, LightGBM (baseline and improved), SHAP interpretability.
Goal: Identify predictors of engagement such as age, income, education, and health status.
RQ2: Is engagement with digital tools associated with better self-rated general and mental health?
Methods: Logistic Regression, HistGradientBoosting, SHAP analysis, balanced evaluation.
Goal: Test whether people who engage with digital tools report better overall health and lower psychological distress.
RQ3: What barriers are reported by individuals who discontinued using digital health tools, and how do these vary across socioeconomic and educational groups?
Methods: CatBoost (minimal and full-feature), SHAP analysis.
Goal: Understand which groups face barriers (financial, motivational, comprehension) and why.
By combining traditional statistical approaches with modern machine learning models and explainability frameworks (SHAP), this project provides new insights into how digital health literacy reflects and reproduces health inequalities in England.

The repository uses the Health Survey for England 2021 (HSE 2021) dataset.
The raw file is hse_2021_eul_v1.csv (ethics-approved, not included here).
A cleaned working file is hse_2021_cleaned.csv.
RQ-specific datasets are generated during preprocessing (e.g., hse_2021_rq2.csv, hse_2021_rq2_binary.csv).

⚠️ Note: Due to ethical restrictions, raw HSE data is not included in this repository. You must request it via UK Data Service and preprocess it accordingly.

🛠️ Installation
Clone the repo and install dependencies:
git clone https://github.com/yourusername/dissertation-dhl.git
cd dissertation-dhlpip install -r requirements.txt


Typical libraries used:
pandas, numpy
scikit-learn
lightgbm
catboost
matplotlib, seaborn
shap
joblib

🚀 Usage Guide
RQ1 – Predictors of Digital Health Tool Engagement

Data preparation
rq1_prepare.py: loads and processes HSE 2021, selects relevant features, handles missing data, splits train/test, saves ML-ready CSVs and preprocessing pipeline.
Baseline LightGBM model
rq1_model_lgbm.py: trains a basic LightGBM classifier, evaluates accuracy, precision, recall, F1, ROC-AUC, and saves SHAP plots.
Improved LightGBM model
rq1_model_lgbm_improved.py: trains an enhanced LightGBM model with early stopping, class imbalance handling, threshold optimisation, ROC/PR curves, SHAP summary & dependence plots.

Saves trained model, plots, and a JSON report.

RQ2 – Digital Health Engagement and Health Outcomes
Dataset preparation
prepare_rq2_dataset.py: extracts variables related to GHQ-12 outcomes and digital tool use, cleans missing data, saves hse_2021_rq2.csv.
Model training
hgbc_rq2_model.py: trains a balanced HistGradientBoostingClassifier to predict GHQ-based binary outcome. Outputs classification report and SHAP interpretability.
Balanced evaluation & visuals
rq2_visuals_balanced.py: generates key visuals (confusion matrix, class distribution, SHAP summary, SHAP importance plots). Saves figures as PNG.

RQ3 – Barriers to Digital Health Engagement
Dataset preparation
prepare_rq3_dataset.py: inspects HSE columns, identifies features for modelling barriers.

Minimal CatBoost model
rq3_catboost_minimal.py: builds a fast interpretable CatBoost model with a small feature set. Outputs classification metrics, ROC-AUC, and feature importance plot.
Full-feature CatBoost model
rq3_catboost_full_features.py: builds a comprehensive CatBoost model with demographics, SES, health, and tool-use predictors. Saves feature importance plots and evaluation metrics.
SHAP analysis
rq3_shap_analysis.py: runs SHAP on the CatBoost full model, producing global interpretability plots (shap_summary_plot.png, shap_bar_plot.png).

📈 Outputs
Each script generates outputs saved locally:
Figures: ROC curves, PR curves, confusion matrices, SHAP bar and summary plots.
Reports: JSON reports with metrics (RQ1).
Models: Trained LightGBM/HistGBM models saved as .joblib.

📖 How to Reproduce
Download HSE 2021 dataset (via UK Data Service, requires permission).
Run preprocessing scripts:
rq1_prepare.py → produces ML-ready CSVs.

prepare_rq2_dataset.py, prepare_rq3_dataset.py → generate RQ-specific datasets.

Train models:
RQ1: rq1_model_lgbm_improved.py
RQ2: hgbc_rq2_model.py / rq2_visuals_balanced.py
RQ3: rq3_catboost_full_features.py / rq3_shap_analysis.py

Inspect results in saved plots and JSON reports.

📌 Notes
Code paths may need updating depending on your local environment (OUT_DIR in RQ1 scripts, dataset file names).
Ensure ethical compliance: raw survey data cannot be redistributed.

👨‍💻 Author
This repository accompanies the MSc Dissertation project by Sumit Kumar (University of Sheffield, 2025)