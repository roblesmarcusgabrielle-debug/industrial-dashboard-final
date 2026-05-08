"""
01_eda_analysis.py
Exploratory Data Analysis on the industrial manufacturing dataset.
Run: python notebooks/01_eda_analysis.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "industrial_data.csv")
df = pd.read_csv(DATA_PATH)
df = df.rename(columns={
    "Air temperature [K]":      "Air_Temp",
    "Process temperature [K]":  "Process_Temp",
    "Rotational speed [rpm]":   "Speed",
    "Torque [Nm]":              "Torque",
    "Tool wear [min]":          "Tool_Wear",
    "Machine failure":          "Machine_Failure",
})
print("── Shape ──"); print(df.shape)
print("\n── dtypes ──"); print(df.dtypes)
print("\n── Missing values ──"); print(df.isnull().sum())
print("\n── Describe ──"); print(df.describe())

print("\n── IQR Outlier Report ──")
num_cols = ["Air_Temp", "Process_Temp", "Speed", "Torque", "Machine_Failure", "Tool_Wear"]
outlier_report = []
for col in num_cols:
    Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
    IQR = Q3 - Q1
    lo, hi = Q1 - 1.5*IQR, Q3 + 1.5*IQR
    mask = (df[col] < lo) | (df[col] > hi)
    outlier_report.append({"Feature": col, "Q1": round(Q1,2), "Q3": round(Q3,2),
                            "IQR": round(IQR,2), "Lower fence": round(lo,2),
                            "Upper fence": round(hi,2), "Outliers": mask.sum()})
print(pd.DataFrame(outlier_report).to_string(index=False))

fig, axes = plt.subplots(2, 3, figsize=(15, 9))
fig.suptitle("EDA — Predictive Maintenance Dataset", fontsize=14, y=1.01)

corr = df[num_cols].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
            ax=axes[0, 0], linewidths=0.3, cbar_kws={"shrink": 0.8})
axes[0, 0].set_title("Correlation Matrix")

axes[0, 1].hist(df["Tool_Wear"], bins=30, color="#185FA5", alpha=0.75, edgecolor="white")
axes[0, 1].set_title("Tool Wear Distribution")
axes[0, 1].set_xlabel("Tool Wear (min)")

axes[0, 2].plot(df["UDI"], df["Tool_Wear"], lw=0.7, color="#1D9E75", alpha=0.8)
axes[0, 2].plot(df["UDI"],
                df["Tool_Wear"].rolling(24).mean(),
                lw=1.5, color="#185FA5", label="24-pt rolling avg")
axes[0, 2].set_title("Tool Wear Over Time (UDI sequence)")
axes[0, 2].legend(fontsize=8)
axes[0, 2].tick_params(axis="x", rotation=30)

axes[1, 0].scatter(df["Air_Temp"], df["Tool_Wear"], alpha=0.3, s=10, color="#185FA5")
axes[1, 0].set_xlabel("Air Temperature (K)"); axes[1, 0].set_ylabel("Tool Wear (min)")
axes[1, 0].set_title("Air Temp vs Tool Wear")

axes[1, 1].scatter(df["Torque"], df["Tool_Wear"], alpha=0.3, s=10, color="#BA7517")
axes[1, 1].set_xlabel("Torque (Nm)"); axes[1, 1].set_ylabel("Tool Wear (min)")
axes[1, 1].set_title("Torque vs Tool Wear")

type_groups = df.groupby("Type")["Tool_Wear"].apply(list)
type_labels = sorted(type_groups.index.tolist())
axes[1, 2].boxplot([type_groups[t] for t in type_labels],
                   labels=type_labels,
                   patch_artist=True,
                   boxprops=dict(facecolor="#E6F1FB"),
                   medianprops=dict(color="#185FA5", lw=2))
axes[1, 2].set_title("Tool Wear by Machine Type")

plt.tight_layout()
out_dir = os.path.join(os.path.dirname(__file__), "..", "models")
os.makedirs(out_dir, exist_ok=True)
plt.savefig(os.path.join(out_dir, "eda_plots.png"), dpi=120, bbox_inches="tight")
print("\n✓ EDA plots saved → models/eda_plots.png")

df_feat = df.sort_values("UDI").copy()
df_feat["lag1"]        = df_feat["Tool_Wear"].shift(1)
df_feat["rolling7"]    = df_feat["Tool_Wear"].rolling(7).mean()
print("\n── Feature-engineered preview (first 5 non-null rows) ──")
print(df_feat[["UDI", "Tool_Wear", "lag1", "rolling7"]].dropna().head())
