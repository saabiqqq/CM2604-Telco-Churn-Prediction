# CM2604 Machine Learning — Telco Customer Churn Prediction

Binary classification pipeline predicting telecommunications customer churn (`Churn = Yes` / `No`) using **K-Nearest Neighbours (KNN)**, **Logistic Regression (LR)**, and **Random Forest (RF)** in `scikit-learn`.

---

## Project Structure

```text
CM2604-Telco-Churn-Prediction/
├── data/
│   └── Telco-Customer-Churn.csv
├── figures/                    # Generated EDA and evaluation plots (fig1–fig8)
├── results/                    # Metrics CSVs, JSON summaries, and best_model.joblib
├── src/
│   ├── eda.py                  # Exploratory Data Analysis (Task 1)
│   ├── train.py                # Preprocessing, tuning, evaluation & fairness audit (Tasks 2 & 3)
│   └── ablation.py             # Gender-removal ablation experiment (Task 3)
├── .gitignore
├── requirements.txt            # Python dependencies
└── README.md
```

---

## Dataset & Pipeline Overview

- **Dataset:** `data/Telco-Customer-Churn.csv` (7,043 rows, 21 columns; 26.5% churn rate — 1,869 `Yes`, 5,174 `No`; 11 blank `TotalCharges` entries where `tenure = 0`).
- **Leakage-Free Preprocessing (`src/train.py`):**
  - Stratified 80/20 train-test split (`SEED = 42`: 5,634 train / 1,409 test).
  - Row-wise engineered features: `n_addons`, `tenure_group`, `is_autopay`, and `charge_per_addon`.
  - `ColumnTransformer` inside a `Pipeline`: median imputation + `StandardScaler` on numeric features, `OneHotEncoder(handle_unknown="ignore", drop="if_binary")` on categorical features, and `passthrough` for `is_autopay`.
- **Experimental Settings:**
  - **Setting A (Default):** `scikit-learn` default hyperparameters.
  - **Setting B (Tuned):** 5-fold `StratifiedKFold` `GridSearchCV` optimising churn-class **F1**.
- **AI Ethics & Ablation (`src/train.py`, `src/ablation.py`):**
  - Subgroup fairness audit (`TPR`, `FPR`, `precision`) across `gender`, `SeniorCitizen`, and `Partner` on the best tuned model (`results/fairness.csv`).
  - Ablation experiment re-fitting the tuned models with `gender` removed (`results/ablation_no_gender.csv`).

---

## Key Results (Test Set, `n = 1,409`)

| Model | Setting | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| KNN | A: Default | 0.7630 | 0.5588 | 0.5080 | 0.5322 | 0.7779 | 0.5184 |
| KNN | B: Tuned | 0.7828 | 0.5966 | 0.5615 | 0.5785 | 0.8287 | 0.6079 |
| Logistic Regression | A: Default | 0.7984 | 0.6510 | 0.5187 | 0.5774 | 0.8423 | 0.6361 |
| Logistic Regression | B: Tuned | 0.7488 | 0.5175 | 0.7914 | 0.6258 | 0.8401 | 0.6295 |
| Random Forest | A: Default | 0.7835 | 0.6117 | 0.5053 | 0.5534 | 0.8173 | 0.6038 |
| **Random Forest** | **B: Tuned** | **0.7729** | **0.5542** | **0.7380** | **0.6330** | **0.8401** | **0.6465** |

- **Best tuned hyperparameters (`results/best_params.json`):**
  - **KNN:** `n_neighbors=41`, `weights="uniform"`, `p=1` (CV F1: `0.593 ± 0.021`)
  - **Logistic Regression:** `C=0.01`, `penalty="l2"`, `solver="liblinear"`, `class_weight="balanced"` (CV F1: `0.629 ± 0.023`)
  - **Random Forest:** `n_estimators=300`, `max_depth=14`, `min_samples_leaf=5`, `max_features="sqrt"`, `class_weight="balanced_subsample"` (CV F1: `0.634 ± 0.018`)

---

## Setup & Execution (Windows PowerShell)

Run all commands from the repository root directory:

### 1. Create / Activate Virtual Environment & Install Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Ensure Output Directories Exist
```powershell
New-Item -ItemType Directory -Force -Path results, figures
```

### 3. Run the ML Pipeline in Order
```powershell
# Step 1: Exploratory Data Analysis -> figures/fig1..fig4 & results/eda.json
python src/eda.py

# Step 2: Model training, tuning, evaluation & fairness audit -> results/ & figures/fig5..fig8
python src/train.py

# Step 3: Gender-removal ablation study (reads results/best_params.json) -> results/ablation_no_gender.csv
python src/ablation.py
```
