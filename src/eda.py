import json
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")
df = pd.read_csv("data/Telco-Customer-Churn.csv")
out = {}
out["shape"] = list(df.shape)
out["dup_ids"] = int(df.customerID.duplicated().sum())

df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
out["missing_total_charges"] = int(df.TotalCharges.isna().sum())
out["missing_tc_tenure"] = df.loc[df.TotalCharges.isna(), "tenure"].tolist()
out["churn_counts"] = df.Churn.value_counts().to_dict()
out["churn_rate"] = float((df.Churn == "Yes").mean())

df["ChurnBin"] = (df.Churn == "Yes").astype(int)
num = ["tenure", "MonthlyCharges", "TotalCharges"]
out["num_desc"] = df[num].describe().round(2).to_dict()

fig, ax = plt.subplots(figsize=(4.5, 3.5))
sns.countplot(data=df, x="Churn", ax=ax, hue="Churn", palette=["#4C72B0", "#C44E52"], legend=False)
for p in ax.patches:
    ax.annotate(f"{int(p.get_height())}", (p.get_x() + p.get_width() / 2, p.get_height()), ha="center", va="bottom")
ax.set_title("Class distribution")
plt.tight_layout(); plt.savefig("figures/fig1_class_balance.png", dpi=150); plt.close()

fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
for a, c in zip(axes, num):
    sns.kdeplot(data=df, x=c, hue="Churn", fill=True, common_norm=False, ax=a, palette=["#4C72B0", "#C44E52"])
    a.set_title(c)
plt.tight_layout(); plt.savefig("figures/fig2_numeric_dist.png", dpi=150); plt.close()

cats = ["Contract", "InternetService", "PaymentMethod", "OnlineSecurity", "TechSupport", "PaperlessBilling", "SeniorCitizen", "Partner", "Dependents", "gender"]
rates = {}
fig, axes = plt.subplots(2, 5, figsize=(18, 7))
for a, c in zip(axes.ravel(), cats):
    r = df.groupby(c).ChurnBin.mean().sort_values(ascending=False)
    rates[c] = r.round(3).to_dict()
    sns.barplot(x=r.index.astype(str), y=r.values, ax=a, color="#C44E52")
    a.set_title(c); a.set_ylabel("Churn rate"); a.set_xlabel("")
    a.tick_params(axis="x", rotation=30)
    a.axhline(out["churn_rate"], ls="--", c="k", lw=0.8)
plt.tight_layout(); plt.savefig("figures/fig3_churn_by_category.png", dpi=130); plt.close()
out["rates"] = rates

enc = df.drop(columns=["customerID", "Churn"]).copy()
enc = pd.get_dummies(enc, drop_first=True).astype(float)
corr = enc.corr()["ChurnBin"].drop("ChurnBin").sort_values()
out["top_corr"] = {"neg": corr.head(6).round(3).to_dict(), "pos": corr.tail(6).round(3).to_dict()}
fig, ax = plt.subplots(figsize=(6, 8))
corr.plot.barh(ax=ax, color=np.where(corr > 0, "#C44E52", "#4C72B0"))
ax.set_title("Correlation of encoded features with churn")
plt.tight_layout(); plt.savefig("figures/fig4_corr_churn.png", dpi=130); plt.close()

out["num_corr"] = df[num].corr().round(3).to_dict()

df["tenure_bin"] = pd.cut(df.tenure, [-1, 12, 24, 48, 72], labels=["0-12", "13-24", "25-48", "49-72"])
out["tenure_bin_rate"] = df.groupby("tenure_bin", observed=True).ChurnBin.mean().round(3).to_dict()
out["monthly_mean_by_churn"] = df.groupby("Churn").MonthlyCharges.mean().round(2).to_dict()
out["tenure_median_by_churn"] = df.groupby("Churn").tenure.median().to_dict()
out["fiber_monthly_mean"] = df.groupby("InternetService").MonthlyCharges.mean().round(2).to_dict()
json.dump(out, open("results/eda.json", "w"), indent=1, default=str)
print(json.dumps(out, indent=1, default=str))
