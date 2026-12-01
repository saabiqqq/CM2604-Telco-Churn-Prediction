import json, warnings
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, recall_score, precision_score, roc_auc_score
warnings.filterwarnings("ignore")
SEED = 42
df = pd.read_csv("data/Telco-Customer-Churn.csv")
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
y = (df.Churn == "Yes").astype(int)
X = df.drop(columns=["customerID", "Churn", "gender"])          # gender removed
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
ADDONS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
def engineer(d):
    d = d.copy()
    d["n_addons"] = (d[ADDONS] == "Yes").sum(axis=1)
    d["tenure_group"] = pd.cut(d["tenure"], [-1, 12, 24, 48, 72], labels=["0-12", "13-24", "25-48", "49-72"]).astype(str)
    d["is_autopay"] = d["PaymentMethod"].str.contains("automatic").astype(int)
    d["charge_per_addon"] = d["MonthlyCharges"] / (1 + d["n_addons"])
    return d
num_cols = ["tenure", "MonthlyCharges", "TotalCharges", "n_addons", "charge_per_addon"]
cat_cols = [c for c in engineer(X_tr.head()).columns if c not in num_cols and c != "is_autopay"]
def pipe(clf):
    return Pipeline([("fe", FunctionTransformer(engineer)), ("ct", ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary"), cat_cols),
        ("bin", "passthrough", ["is_autopay"])])), ("clf", clf)])
bp = json.load(open("results/best_params.json"))
tuned = {
  "KNN": KNeighborsClassifier(n_neighbors=41, p=1, weights="uniform"),
  "Logistic Regression": LogisticRegression(C=0.01, penalty="l2", solver="liblinear", class_weight="balanced", max_iter=2000, random_state=SEED),
  "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=14, min_samples_leaf=5, max_features="sqrt", class_weight="balanced_subsample", random_state=SEED, n_jobs=-1)}
rows = []
for n, c in tuned.items():
    m = pipe(c).fit(X_tr, y_tr); p = m.predict_proba(X_te)[:, 1]; pr = (p >= .5).astype(int)
    rows.append(dict(Model=n, Precision=precision_score(y_te, pr), Recall=recall_score(y_te, pr), F1=f1_score(y_te, pr), ROC_AUC=roc_auc_score(y_te, p)))
A = pd.DataFrame(rows).round(4); print(A); A.to_csv("results/ablation_no_gender.csv", index=False)
