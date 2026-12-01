
import json, time, warnings
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_validate
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             average_precision_score, confusion_matrix, roc_curve, precision_recall_curve)

warnings.filterwarnings("ignore")
SEED = 42
sns.set_theme(style="whitegrid")

# ---------------------------------------------------------------- data
df = pd.read_csv("data/Telco-Customer-Churn.csv")
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
y = (df.Churn == "Yes").astype(int)
X = df.drop(columns=["customerID", "Churn"])
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)

ADDONS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]

def engineer(d):
    """Row-wise feature engineering (no statistics learnt from data -> no leakage)."""
    d = d.copy()
    d["n_addons"] = (d[ADDONS] == "Yes").sum(axis=1)
    d["tenure_group"] = pd.cut(d["tenure"], [-1, 12, 24, 48, 72], labels=["0-12", "13-24", "25-48", "49-72"]).astype(str)
    d["is_autopay"] = d["PaymentMethod"].str.contains("automatic").astype(int)
    d["charge_per_addon"] = d["MonthlyCharges"] / (1 + d["n_addons"])
    return d

num_cols = ["tenure", "MonthlyCharges", "TotalCharges", "n_addons", "charge_per_addon"]
cat_cols = [c for c in engineer(X_tr.head()).columns if c not in num_cols and c != "is_autopay"]
bin_cols = ["is_autopay"]

def make_pre():
    return Pipeline([
        ("fe", FunctionTransformer(engineer)),
        ("ct", ColumnTransformer([
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary"), cat_cols),
            ("bin", "passthrough", bin_cols)]))])

def pipe(clf): return Pipeline([("pre", make_pre()), ("clf", clf)])

models = {
    "KNN": pipe(KNeighborsClassifier()),
    "Logistic Regression": pipe(LogisticRegression(max_iter=2000, random_state=SEED)),
    "Random Forest": pipe(RandomForestClassifier(random_state=SEED, n_jobs=-1)),
}
grids = {
    "KNN": {"clf__n_neighbors": [5, 11, 15, 21, 31, 41, 51], "clf__weights": ["uniform", "distance"], "clf__p": [1, 2]},
    "Logistic Regression": {"clf__C": [0.001, 0.01, 0.1, 1, 10, 100], "clf__penalty": ["l1", "l2"],
                            "clf__solver": ["liblinear"], "clf__class_weight": [None, "balanced"]},
    "Random Forest": {"clf__n_estimators": [300], "clf__max_depth": [None, 6, 10, 14],
                      "clf__min_samples_leaf": [1, 3, 5, 10], "clf__max_features": ["sqrt", 0.3],
                      "clf__class_weight": [None, "balanced_subsample"]},
}

def metrics(m, Xs, ys, thr=0.5):
    p = m.predict_proba(Xs)[:, 1]; pred = (p >= thr).astype(int)
    return dict(Accuracy=accuracy_score(ys, pred), Precision=precision_score(ys, pred), Recall=recall_score(ys, pred),
                F1=f1_score(ys, pred), ROC_AUC=roc_auc_score(ys, p), PR_AUC=average_precision_score(ys, p)), p, pred

cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
scoring = {"acc": "accuracy", "prec": "precision", "rec": "recall", "f1": "f1", "auc": "roc_auc"}
res, probs, preds, fitted, best_params, cv_summ = {}, {}, {}, {}, {}, {}

for name, base in models.items():
    # ---------- Setting A: defaults
    t = time.time(); base.fit(X_tr, y_tr)
    m, p, pr = metrics(base, X_te, y_te)
    res[(name, "A: Default")] = m; probs[(name, "A: Default")] = p; preds[(name, "A: Default")] = pr
    cvr = cross_validate(base, X_tr, y_tr, cv=cv, scoring=scoring, n_jobs=-1)
    cv_summ[(name, "A: Default")] = {k: (cvr[f"test_{k}"].mean(), cvr[f"test_{k}"].std()) for k in scoring}
    # ---------- Setting B: tuned
    gs = GridSearchCV(clone(base), grids[name], scoring="f1", cv=cv, n_jobs=-1, refit=True)
    gs.fit(X_tr, y_tr)
    best_params[name] = {k.replace("clf__", ""): v for k, v in gs.best_params_.items()}
    best_params[name]["cv_best_F1"] = gs.best_score_
    fitted[name] = gs.best_estimator_
    m, p, pr = metrics(gs.best_estimator_, X_te, y_te)
    res[(name, "B: Tuned")] = m; probs[(name, "B: Tuned")] = p; preds[(name, "B: Tuned")] = pr
    cvr = cross_validate(gs.best_estimator_, X_tr, y_tr, cv=cv, scoring=scoring, n_jobs=-1)
    cv_summ[(name, "B: Tuned")] = {k: (cvr[f"test_{k}"].mean(), cvr[f"test_{k}"].std()) for k in scoring}
    print(name, "done", round(time.time() - t, 1), "s", best_params[name], flush=True)

R = pd.DataFrame(res).T.round(4); R.index.names = ["Model", "Setting"]
print(R)
R.to_csv("results/test_metrics.csv")
pd.DataFrame({f"{k[0]} | {k[1]}": {m: f"{v[0]:.3f} ± {v[1]:.3f}" for m, v in d.items()} for k, d in cv_summ.items()}).T.to_csv("results/cv_metrics.csv")
json.dump(best_params, open("results/best_params.json", "w"), indent=1, default=str)

# ---------------------------------------------------------------- figures
cols = {"KNN": "#55A868", "Logistic Regression": "#4C72B0", "Random Forest": "#C44E52"}
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for name in models:
    for s, ls in [("A: Default", ":"), ("B: Tuned", "-")]:
        fpr, tpr, _ = roc_curve(y_te, probs[(name, s)])
        axes[0].plot(fpr, tpr, ls, c=cols[name], label=f"{name} ({s[0]}) AUC={R.loc[(name, s), 'ROC_AUC']:.3f}")
        pp, rr, _ = precision_recall_curve(y_te, probs[(name, s)])
        axes[1].plot(rr, pp, ls, c=cols[name], label=f"{name} ({s[0]}) AP={R.loc[(name, s), 'PR_AUC']:.3f}")
axes[0].plot([0, 1], [0, 1], "k--", lw=0.7); axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curves (test set)")
axes[1].axhline(y_te.mean(), c="k", ls="--", lw=0.7); axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision-recall curves (test set)")
axes[0].legend(fontsize=7); axes[1].legend(fontsize=7)
plt.tight_layout(); plt.savefig("figures/fig5_roc_pr.png", dpi=150); plt.close()

fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
cms = {}
for a, name in zip(axes, models):
    cm = confusion_matrix(y_te, preds[(name, "B: Tuned")]); cms[name] = cm.tolist()
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=a, xticklabels=["No", "Yes"], yticklabels=["No", "Yes"])
    a.set(title=f"{name} (tuned)", xlabel="Predicted", ylabel="Actual")
plt.tight_layout(); plt.savefig("figures/fig6_confusion.png", dpi=150); plt.close()
json.dump(cms, open("results/confusion.json", "w"))

# feature importance / coefficients
rf = fitted["Random Forest"]; lr = fitted["Logistic Regression"]
names = rf.named_steps["pre"].named_steps["ct"].get_feature_names_out()
names = [n.split("__", 1)[1] for n in names]
imp = pd.Series(rf.named_steps["clf"].feature_importances_, index=names).sort_values(ascending=False).head(12)
coef = pd.Series(lr.named_steps["clf"].coef_[0], index=names)
coef_top = coef.reindex(coef.abs().sort_values(ascending=False).head(12).index).sort_values()
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
imp[::-1].plot.barh(ax=axes[0], color="#C44E52"); axes[0].set_title("Random Forest: impurity importance")
coef_top.plot.barh(ax=axes[1], color=np.where(coef_top > 0, "#C44E52", "#4C72B0")); axes[1].set_title("Logistic Regression: coefficients")
plt.tight_layout(); plt.savefig("figures/fig7_importance.png", dpi=150); plt.close()
imp.round(4).to_csv("results/rf_importance.csv"); coef_top.round(3).to_csv("results/lr_coef.csv")

# F1 by model/setting bar chart
fig, ax = plt.subplots(figsize=(7, 3.8))
R["F1"].unstack().plot.bar(ax=ax, rot=0, color=["#8172B2", "#CCB974"]); ax.set_ylabel("F1 (churn class)"); ax.set_title("F1 on test set: default vs tuned")
plt.tight_layout(); plt.savefig("figures/fig8_f1_compare.png", dpi=150); plt.close()

# ---------------------------------------------------------------- fairness audit on the tuned best model (by F1)
best = R.xs("B: Tuned", level="Setting")["F1"].idxmax(); print("Best tuned by F1:", best)
pred = preds[(best, "B: Tuned")]; rows = []
for attr in ["gender", "SeniorCitizen", "Partner"]:
    for g in sorted(X_te[attr].unique(), key=str):
        mask = (X_te[attr] == g).values
        tn, fp, fn, tp = confusion_matrix(y_te[mask], pred[mask]).ravel()
        rows.append(dict(attribute=attr, group=g, n=int(mask.sum()), base_rate=y_te[mask].mean(), positive_rate=pred[mask].mean(),
                         TPR=tp / (tp + fn), FPR=fp / (fp + tn), precision=tp / (tp + fp)))
F = pd.DataFrame(rows).round(3); print(F); F.to_csv("results/fairness.csv", index=False)
joblib.dump(fitted[best], "results/best_model.joblib")
