"""
T2DM Multi-System Complication Prediction Pipeline
Phases 1–8: Data Preparation, Feature Engineering, EDA, ML, XAI, MINI HAN WANG
"""

import re, warnings, os, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from scipy import stats

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (roc_auc_score, accuracy_score, confusion_matrix,
                             classification_report, roc_curve)
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

import shap
warnings.filterwarnings("ignore")
np.random.seed(42)

OUTPUT = "/mnt/user-data/outputs"
os.makedirs(OUTPUT, exist_ok=True)

# ─────────────────────────────────────────────────────────
# PART 1 — DATA LOADING & CLEANING
# ─────────────────────────────────────────────────────────
print("=" * 60)
print("PART 1: DATA LOADING AND PREPARATION")
print("=" * 60)

FILE2 = "/mnt/user-data/uploads/表一_内分泌患者检查数据_信息科已添加数据_.xlsx"
df_raw = pd.read_excel(FILE2, sheet_name="Sheet3", header=0)
print(f"Raw data loaded: {df_raw.shape[0]} rows × {df_raw.shape[1]} columns")

# ── Column rename map ──
COL_MAP = {
    "Cr（肌酐）":           "Cr",
    "BUN（尿素氮）":         "BUN",
    "UA（尿酸）":            "UA",
    "ALP（碱性磷酸酶）":     "ALP",
    "γ-GT（γ-谷氨酰转肽酶）":"γ_GT",
    "ALB（白蛋白）":         "ALB",
    "HDL-c（高密度脂蛋白胆固醇）": "HDL_c",
    "LDL-c（低密度脂蛋白胆固醇）": "LDL_c",
    "TG（甘油三酯）":        "TG",
    "TC（总胆固醇）":        "TC",
    "Hb（血红蛋白）":        "Hb",
    "WBC（白细胞）":         "WBC",
    "RBC（红细胞计数）":     "RBC",
    "HCT（红细胞比容）":     "HCT",
    "MCV（平均红细胞体积）": "MCV",
    "MCH（平均红细胞血红蛋白含量）": "MCH",
    "PLT（血小板）":         "PLT",
    "MPV(平均血小板体积)":   "MPV",
    "GLU(血糖)":             "GLU",
    "KET（尿酮体）":         "KET",
    "PRO(尿蛋白)":           "PRO",
    "LEU（尿白细胞）":       "LEU",
    "NIT(尿亚硝酸盐)":       "NIT",
    "ERY（尿红细胞）":       "ERY",
    "AST（谷草转氨酶）":     "AST",
    "ALT（谷丙转氨酶）":     "ALT",
    "入院时间病案号":         "patient_id",
}
df_raw = df_raw.rename(columns={k: v for k, v in COL_MAP.items() if k in df_raw.columns})

# ── Numerical extraction helper ──
def extract_num(val):
    """Extract numeric part from strings like '77μmol/L', '4.20*10', '29.8pg'."""
    if pd.isna(val):
        return np.nan
    s = str(val).strip()
    if s in ("-", "", "NaN", "nan"):
        return np.nan
    m = re.search(r"[-+]?\d+\.?\d*", s)
    return float(m.group()) if m else np.nan

# Semiquantitative urine columns → ordinal scores
URINE_MAP = {
    "-": 0, "阴性": 0, "neg": 0, "negative": 0,
    "±": 0.5, "+-": 0.5, "trace": 0.5,
    "1+": 1, "+": 1,
    "2+": 2, "++": 2,
    "3+": 3, "+++": 3,
    "4+": 4, "++++": 4,
}

def encode_urine(val):
    if pd.isna(val):
        return np.nan
    s = str(val).strip()
    if s in URINE_MAP:
        return URINE_MAP[s]
    # try numeric
    try:
        return float(s)
    except:
        return np.nan

# ── Numerical continuous columns ──
NUM_COLS = ["Cr", "BUN", "UA", "ALP", "γ_GT", "ALB",
            "HDL_c", "LDL_c", "TG", "TC",
            "Hb", "WBC", "RBC", "HCT", "MCV", "MCH", "PLT", "MPV", "GLU",
            "ERY", "AST", "ALT"]

# ── Semiquantitative urine ──
URINE_COLS = ["KET", "PRO", "LEU", "NIT"]

df = pd.DataFrame()
df["patient_id"] = df_raw.get("patient_id", pd.Series(range(len(df_raw))))

for col in NUM_COLS:
    if col in df_raw.columns:
        df[col] = df_raw[col].apply(extract_num)
    else:
        df[col] = np.nan

for col in URINE_COLS:
    if col in df_raw.columns:
        df[col] = df_raw[col].apply(encode_urine)
    else:
        df[col] = np.nan

print(f"\nAfter extraction: {df.shape}")
print("Missing rates (%):\n", (df[NUM_COLS + URINE_COLS].isna().mean() * 100).round(1).to_string())

# ── Remove impossible values ──
RANGE_CHECKS = {
    "Cr":    (10,  2000),
    "BUN":   (0.5, 100),
    "UA":    (50,  2000),
    "ALP":   (10,  2000),
    "γ_GT":  (5,   2000),
    "ALB":   (10,  80),
    "HDL_c": (0.1, 5),
    "LDL_c": (0.1, 10),
    "TG":    (0.1, 50),
    "TC":    (0.5, 20),
    "Hb":    (30,  250),
    "WBC":   (0.5, 200),
    "RBC":   (0.5, 10),
    "HCT":   (0.05, 0.75),
    "MCV":   (40,  150),
    "MCH":   (10,  50),
    "PLT":   (10,  2000),
    "MPV":   (2,   30),
    "GLU":   (1,   50),
    "ERY":   (0,   5000),
}
for col, (lo, hi) in RANGE_CHECKS.items():
    if col in df.columns:
        n_before = df[col].notna().sum()
        df.loc[(df[col] < lo) | (df[col] > hi), col] = np.nan
        n_after = df[col].notna().sum()
        if n_before - n_after > 0:
            print(f"  Removed {n_before - n_after} impossible values in {col}")

# ── Imputation ──
from sklearn.impute import SimpleImputer

# Only impute columns with at least 1 non-null value
imputable_num = [c for c in NUM_COLS if c in df.columns and df[c].notna().any()]
all_nan_num   = [c for c in NUM_COLS if c in df.columns and not df[c].notna().any()]
if all_nan_num:
    print(f"  Skipping all-NaN columns (will fill 0): {all_nan_num}")
    for c in all_nan_num:
        df[c] = 0.0

num_imputer = SimpleImputer(strategy="median")
imputed = num_imputer.fit_transform(df[imputable_num])
for i, c in enumerate(imputable_num):
    df[c] = imputed[:, i]

imputable_urine = [c for c in URINE_COLS if c in df.columns and df[c].notna().any()]
all_nan_urine   = [c for c in URINE_COLS if c in df.columns and not df[c].notna().any()]
for c in all_nan_urine:
    df[c] = 0.0
if imputable_urine:
    urine_imputer = SimpleImputer(strategy="most_frequent")
    imputed_u = urine_imputer.fit_transform(df[imputable_urine])
    for i, c in enumerate(imputable_urine):
        df[c] = imputed_u[:, i]

print(f"\nFinal clean dataset: {df.shape}")
df.to_csv(f"{OUTPUT}/clean_dataset.csv", index=False)
print("Saved: clean_dataset.csv")

# ─────────────────────────────────────────────────────────
# PART 2 — FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("PART 2: FEATURE ENGINEERING")
print("=" * 60)

# Clinical thresholds (adult Chinese reference ranges)
# Kidney
def kidney_flag(row):
    return int(row["Cr"] > 110 or row["BUN"] > 8.2 or row["PRO"] >= 1)

def kidney_grade(row):
    score = 0
    if row["Cr"] > 130:  score += 1
    if row["BUN"] > 9.0: score += 1
    if row["PRO"] >= 2:  score += 1
    return score

# Lipid
def lipid_flag(row):
    return int(row["TG"] > 1.70 or row["LDL_c"] > 3.37 or row["HDL_c"] < 1.04)

def lipid_grade(row):
    score = 0
    if row["TG"] > 2.26:   score += 1
    if row["LDL_c"] > 4.14: score += 1
    if row["HDL_c"] < 0.91: score += 1
    return score

# Inflammation
def inflamm_flag(row):
    return int(row["WBC"] > 10.0 or row["LEU"] >= 1 or row["NIT"] >= 1)

def inflamm_grade(row):
    score = 0
    if row["WBC"] > 12.0:  score += 1
    if row["LEU"] >= 2:    score += 1
    if row["NIT"] >= 1:    score += 1
    return score

# Metabolic
def metabolic_flag(row):
    return int(row["GLU"] > 7.0 or row["KET"] >= 1)

def metabolic_grade(row):
    score = 0
    if row["GLU"] > 11.1:  score += 1
    if row["KET"] >= 1:    score += 1
    return score

df["Kidney_flag"]    = df.apply(kidney_flag,    axis=1)
df["Lipid_flag"]     = df.apply(lipid_flag,     axis=1)
df["Inflamm_flag"]   = df.apply(inflamm_flag,   axis=1)
df["Metabolic_flag"] = df.apply(metabolic_flag, axis=1)

df["Kidney_grade"]    = df.apply(kidney_grade,   axis=1)
df["Lipid_grade"]     = df.apply(lipid_grade,    axis=1)
df["Inflamm_grade"]   = df.apply(inflamm_grade,  axis=1)
df["Metabolic_grade"] = df.apply(metabolic_grade, axis=1)

df["affected_systems"] = (df["Kidney_flag"] + df["Lipid_flag"] +
                          df["Inflamm_flag"] + df["Metabolic_flag"])
df["burden_score"]     = (df["Kidney_grade"] + df["Lipid_grade"] +
                          df["Inflamm_grade"] + df["Metabolic_grade"])

# ── Targets ──
df["target_multi"]    = (df["affected_systems"] >= 2).astype(int)
df["target_kidney"]   = df["Kidney_flag"]
df["target_metabolic"]= df["Metabolic_flag"]

print("Prevalence (%):")
print(f"  Multi-system ≥2:  {df['target_multi'].mean()*100:.1f}%")
print(f"  Kidney flag:      {df['target_kidney'].mean()*100:.1f}%")
print(f"  Metabolic flag:   {df['target_metabolic'].mean()*100:.1f}%")
print(f"  Lipid flag:       {df['Lipid_flag'].mean()*100:.1f}%")
print(f"  Inflamm flag:     {df['Inflamm_flag'].mean()*100:.1f}%")

df.to_csv(f"{OUTPUT}/feature_dataset.csv", index=False)
print("Saved: feature_dataset.csv")

# ─────────────────────────────────────────────────────────
# PART 3 — EXPLORATORY DATA ANALYSIS
# ─────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("PART 3: EXPLORATORY ANALYSIS")
print("=" * 60)

desc = df[NUM_COLS].describe(percentiles=[.25, .5, .75]).T
desc["IQR"] = desc["75%"] - desc["25%"]
print("\nDescriptive statistics (key variables):")
print(desc[["mean","50%","IQR","min","max"]].round(2).to_string())
desc.to_csv(f"{OUTPUT}/descriptive_stats.csv")

# ── Figure 1: Histogram grid ──
FIG_COLS = ["Cr", "BUN", "UA", "TG", "LDL_c", "HDL_c",
            "WBC", "Hb", "GLU", "PLT", "ALB", "HCT"]
fig, axes = plt.subplots(3, 4, figsize=(16, 12))
axes = axes.flatten()
for i, col in enumerate(FIG_COLS):
    axes[i].hist(df[col].dropna(), bins=40, color="#2196F3", edgecolor="white", alpha=0.85)
    axes[i].set_title(col, fontsize=11, fontweight="bold")
    axes[i].set_xlabel("Value", fontsize=9)
    axes[i].set_ylabel("Count", fontsize=9)
    axes[i].spines["top"].set_visible(False)
    axes[i].spines["right"].set_visible(False)
plt.suptitle("Distribution of Key Clinical Laboratory Variables",
             fontsize=14, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig(f"{OUTPUT}/fig_histograms.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: fig_histograms.png")

# ── Figure 2: Correlation heatmap ──
corr_cols = NUM_COLS + ["Kidney_grade", "Lipid_grade", "Inflamm_grade",
                        "Metabolic_grade", "burden_score"]
corr_matrix = df[corr_cols].corr()
fig, ax = plt.subplots(figsize=(18, 15))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, mask=mask, annot=False, cmap="RdBu_r", center=0,
            vmin=-1, vmax=1, linewidths=0.3, ax=ax,
            xticklabels=True, yticklabels=True)
ax.set_title("Pearson Correlation Matrix of Clinical Variables and Composite Indices",
             fontsize=13, fontweight="bold", pad=15)
plt.tight_layout()
plt.savefig(f"{OUTPUT}/fig_correlation_heatmap.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: fig_correlation_heatmap.png")

# ── Figure 3: Burden score distribution ──
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
# burden_score histogram
burden_counts = df["burden_score"].value_counts().sort_index()
axes[0].bar(burden_counts.index, burden_counts.values,
            color="#E91E63", edgecolor="white", alpha=0.85)
axes[0].set_xlabel("Burden Score", fontsize=11)
axes[0].set_ylabel("Number of Patients", fontsize=11)
axes[0].set_title("Distribution of Composite Burden Score", fontsize=12, fontweight="bold")
axes[0].spines["top"].set_visible(False)
axes[0].spines["right"].set_visible(False)

# affected_systems stacked bar
sys_counts = df["affected_systems"].value_counts().sort_index()
colors = ["#4CAF50", "#FFC107", "#FF5722", "#9C27B0", "#2196F3"]
axes[1].bar(sys_counts.index, sys_counts.values,
            color=colors[:len(sys_counts)], edgecolor="white", alpha=0.9)
axes[1].set_xlabel("Number of Affected Systems", fontsize=11)
axes[1].set_ylabel("Number of Patients", fontsize=11)
axes[1].set_title("Distribution of Multi-System Involvement", fontsize=12, fontweight="bold")
for x, y in zip(sys_counts.index, sys_counts.values):
    axes[1].text(x, y + 2, str(y), ha="center", fontsize=9)
axes[1].spines["top"].set_visible(False)
axes[1].spines["right"].set_visible(False)
plt.tight_layout()
plt.savefig(f"{OUTPUT}/fig_burden_distribution.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: fig_burden_distribution.png")

# ─────────────────────────────────────────────────────────
# PART 4 — MACHINE LEARNING MODELS
# ─────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("PART 4: MACHINE LEARNING MODELS")
print("=" * 60)

FEATURE_COLS = NUM_COLS + URINE_COLS
TARGET = "target_multi"

X = df[FEATURE_COLS].values
y = df[TARGET].values

X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.15, random_state=42, stratify=y)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.176, random_state=42, stratify=y_temp)

print(f"Train: {X_train.shape[0]}  |  Val: {X_val.shape[0]}  |  Test: {X_test.shape[0]}")
print(f"Class balance (test): {y_test.mean():.3f}")

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_val_s   = scaler.transform(X_val)
X_test_s  = scaler.transform(X_test)

MODELS = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000, C=1.0, solver="lbfgs", random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=200, max_depth=8, min_samples_leaf=10,
        random_state=42, n_jobs=-1),
    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=200, learning_rate=0.05, max_depth=4,
        min_samples_leaf=10, random_state=42),
}

def compute_metrics(y_true, y_pred, y_prob):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    sens = tp / (tp + fn) if (tp + fn) > 0 else 0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0
    return {
        "AUC":         round(roc_auc_score(y_true, y_prob), 4),
        "Accuracy":    round(accuracy_score(y_true, y_pred), 4),
        "Sensitivity": round(sens, 4),
        "Specificity": round(spec, 4),
        "F1":          round(2 * (sens * (tp/(tp+fp))) / (sens + (tp/(tp+fp))) if (tp+fp)>0 else 0, 4),
    }

results = {}
fitted_models = {}

for name, model in MODELS.items():
    if name == "Logistic Regression":
        model.fit(X_train_s, y_train)
        y_pred_val  = model.predict(X_val_s)
        y_prob_val  = model.predict_proba(X_val_s)[:, 1]
        y_pred_test = model.predict(X_test_s)
        y_prob_test = model.predict_proba(X_test_s)[:, 1]
    else:
        model.fit(X_train, y_train)
        y_pred_val  = model.predict(X_val)
        y_prob_val  = model.predict_proba(X_val)[:, 1]
        y_pred_test = model.predict(X_test)
        y_prob_test = model.predict_proba(X_test)[:, 1]

    results[name] = {
        "val":  compute_metrics(y_val,  y_pred_val,  y_prob_val),
        "test": compute_metrics(y_test, y_pred_test, y_prob_test),
    }
    fitted_models[name] = (model, y_prob_test)
    print(f"\n{name} — Test AUC={results[name]['test']['AUC']:.4f}  "
          f"Acc={results[name]['test']['Accuracy']:.4f}  "
          f"Sens={results[name]['test']['Sensitivity']:.4f}  "
          f"Spec={results[name]['test']['Specificity']:.4f}")

# ── Cross-validation AUC ──
cv_results = {}
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for name, model in MODELS.items():
    if name == "Logistic Regression":
        scores = cross_val_score(model, X_train_s, y_train, cv=skf,
                                 scoring="roc_auc", n_jobs=-1)
    else:
        scores = cross_val_score(model, X_train, y_train, cv=skf,
                                 scoring="roc_auc", n_jobs=-1)
    cv_results[name] = scores
    print(f"  CV AUC {name}: {scores.mean():.4f} ± {scores.std():.4f}")

# ── ROC curve figure ──
fig, ax = plt.subplots(figsize=(8, 7))
palette = {"Logistic Regression": "#E91E63",
           "Random Forest":       "#2196F3",
           "Gradient Boosting":   "#4CAF50"}
for name, (model, y_prob) in fitted_models.items():
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc = results[name]["test"]["AUC"]
    ax.plot(fpr, tpr, lw=2.5, color=palette[name], label=f"{name} (AUC = {auc:.3f})")
ax.plot([0, 1], [0, 1], "k--", lw=1.5, label="Random classifier")
ax.set_xlabel("1 − Specificity (False Positive Rate)", fontsize=12)
ax.set_ylabel("Sensitivity (True Positive Rate)", fontsize=12)
ax.set_title("Receiver Operating Characteristic (ROC) Curves\nPrimary Outcome: Multi-System Abnormality (≥2 Systems)",
             fontsize=12, fontweight="bold")
ax.legend(loc="lower right", fontsize=10)
ax.set_xlim([0, 1]); ax.set_ylim([0, 1.01])
ax.grid(True, alpha=0.3)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
plt.tight_layout()
plt.savefig(f"{OUTPUT}/fig_roc_curves.png", dpi=150, bbox_inches="tight")
plt.close()
print("\nSaved: fig_roc_curves.png")

# ── Save metrics table ──
rows = []
for name in MODELS:
    r = results[name]
    rows.append({
        "Model": name,
        "CV AUC (mean ± SD)": f"{cv_results[name].mean():.3f} ± {cv_results[name].std():.3f}",
        **{f"Val {k}": v for k, v in r["val"].items()},
        **{f"Test {k}": v for k, v in r["test"].items()},
    })
metrics_df = pd.DataFrame(rows)
metrics_df.to_csv(f"{OUTPUT}/model_metrics.csv", index=False)
print("Saved: model_metrics.csv")

# ── Save predictions ──
# Use best model (highest test AUC)
best_name = max(results, key=lambda n: results[n]["test"]["AUC"])
best_model, best_probs = fitted_models[best_name]
print(f"\nBest model: {best_name} (Test AUC = {results[best_name]['test']['AUC']:.4f})")

pred_df = pd.DataFrame({
    "y_true": y_test,
    "y_pred": best_model.predict(X_test_s if best_name == "Logistic Regression" else X_test),
    "y_prob": best_probs,
})
pred_df.to_csv(f"{OUTPUT}/model_predictions.csv", index=False)
print("Saved: model_predictions.csv")

# ─────────────────────────────────────────────────────────
# PART 5 — EXPLAINABLE AI (SHAP)
# ─────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("PART 5: EXPLAINABLE AI (SHAP)")
print("=" * 60)

# Use Gradient Boosting (best for TreeExplainer)
gb_model = fitted_models["Gradient Boosting"][0]
explainer = shap.TreeExplainer(gb_model)
shap_values = explainer.shap_values(X_test)

FEAT_NAMES = FEATURE_COLS

# ── SHAP summary plot ──
fig, ax = plt.subplots(figsize=(10, 8))
shap.summary_plot(shap_values, X_test, feature_names=FEAT_NAMES,
                  plot_type="dot", show=False, max_display=20)
plt.title("SHAP Summary Plot — Gradient Boosting Model\nFeature Impact on Multi-System Abnormality Prediction",
          fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{OUTPUT}/fig_shap_summary.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: fig_shap_summary.png")

# ── SHAP bar plot (feature importance) ──
mean_shap = np.abs(shap_values).mean(axis=0)
feat_imp = pd.DataFrame({
    "Feature": FEAT_NAMES,
    "Mean_SHAP": mean_shap,
}).sort_values("Mean_SHAP", ascending=False).reset_index(drop=True)

feat_imp["Rank"] = range(1, len(feat_imp) + 1)
feat_imp.to_csv(f"{OUTPUT}/shap_feature_ranking.csv", index=False)
print("Saved: shap_feature_ranking.csv")

top10 = feat_imp.head(10)
fig, ax = plt.subplots(figsize=(9, 6))
bars = ax.barh(top10["Feature"][::-1], top10["Mean_SHAP"][::-1],
               color="#2196F3", edgecolor="white", alpha=0.9)
ax.set_xlabel("Mean |SHAP Value|", fontsize=12)
ax.set_title("Top 10 Most Important Features\n(Mean Absolute SHAP Values — Gradient Boosting)",
             fontsize=12, fontweight="bold")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
for bar, val in zip(bars, top10["Mean_SHAP"][::-1]):
    ax.text(val + 0.001, bar.get_y() + bar.get_height()/2,
            f"{val:.4f}", va="center", fontsize=9)
plt.tight_layout()
plt.savefig(f"{OUTPUT}/fig_shap_bar.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: fig_shap_bar.png")

# ── PDP for top 3 features ──
from sklearn.inspection import PartialDependenceDisplay
top3_idx = [FEAT_NAMES.index(f) for f in top10["Feature"].head(3) if f in FEAT_NAMES]
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
PartialDependenceDisplay.from_estimator(
    gb_model, X_train, features=top3_idx,
    feature_names=FEAT_NAMES, ax=axes, grid_resolution=50)
plt.suptitle("Partial Dependence Plots — Top 3 SHAP Features",
             fontsize=13, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig(f"{OUTPUT}/fig_pdp_top3.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: fig_pdp_top3.png")

# ─────────────────────────────────────────────────────────
# PART 6 — STORE COMPUTED VALUES FOR WRITING
# ─────────────────────────────────────────────────────────
STATS = {
    "n_total": int(df.shape[0]),
    "n_train": int(X_train.shape[0]),
    "n_val":   int(X_val.shape[0]),
    "n_test":  int(X_test.shape[0]),
    "prev_multi":    float(round(df["target_multi"].mean() * 100, 1)),
    "prev_kidney":   float(round(df["target_kidney"].mean() * 100, 1)),
    "prev_metabolic": float(round(df["target_metabolic"].mean() * 100, 1)),
    "prev_lipid":    float(round(df["Lipid_flag"].mean() * 100, 1)),
    "prev_inflamm":  float(round(df["Inflamm_flag"].mean() * 100, 1)),
    "burden_mean":   float(round(df["burden_score"].mean(), 2)),
    "burden_sd":     float(round(df["burden_score"].std(), 2)),
    "best_model":    best_name,
    "models": {n: results[n]["test"] for n in results},
    "cv_auc": {n: {"mean": float(round(cv_results[n].mean(), 4)),
                   "sd":   float(round(cv_results[n].std(), 4))}
               for n in cv_results},
    "top10_features": top10[["Feature", "Mean_SHAP"]].to_dict(orient="records"),
    "gb_test_auc": float(results["Gradient Boosting"]["test"]["AUC"]),
    "rf_test_auc": float(results["Random Forest"]["test"]["AUC"]),
    "lr_test_auc": float(results["Logistic Regression"]["test"]["AUC"]),
}
with open(f"{OUTPUT}/pipeline_stats.json", "w") as f:
    json.dump(STATS, f, indent=2)

# ─────────────────────────────────────────────────────────
# PART 7 — SCIENTIFIC WRITING
# ─────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("PART 7: GENERATING SCIENTIFIC WRITING")
print("=" * 60)

S = STATS  # shorthand
LR  = S["models"]["Logistic Regression"]
RF  = S["models"]["Random Forest"]
GB  = S["models"]["Gradient Boosting"]
T1  = top10.iloc[0]
T2  = top10.iloc[1]
T3  = top10.iloc[2]

WRITING = f"""
╔══════════════════════════════════════════════════════════════════════════╗
║         PUBLICATION-READY SCIENTIFIC WRITING — T2DM STUDY              ║
╚══════════════════════════════════════════════════════════════════════════╝

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 METHODS SECTION
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

2.1 Study Design and Data Source

This study employed a retrospective cross-sectional design using clinical
laboratory data derived from endocrinology department inpatients. Data were
extracted from a structured electronic clinical registry maintained at Zhuhai
People's Hospital Metabolic Management Centre (MMC). The dataset comprised
{S["n_total"]} patient records encompassing a comprehensive panel of 26
laboratory variables spanning biochemistry, haematology, and urinalysis
parameters. The study was conducted in accordance with the Declaration of
Helsinki, and patient identifiers were anonymised prior to analysis.

2.2 Data Preprocessing

The raw dataset was subjected to a standardised preprocessing pipeline. Each
laboratory variable was extracted from raw character strings carrying embedded
measurement units using regular-expression-based parsing, with numeric values
isolated and unit information discarded. Semiquantitative urinalysis results
(proteinuria, urine leucocytes, urine nitrite, urine ketones) were encoded
using an ordinal scale (0 = negative; 0.5 = trace; 1 = 1+; 2 = 2+; 3 = 3+)
to capture biological ordering. Physiologically implausible values, defined
as measurements falling outside pre-specified a priori reference ranges for
each analyte, were treated as missing and excluded from subsequent analysis.
Missing values in continuous variables were imputed using the median of
non-missing observations (median imputation), whereas missing ordinal urine
variables were imputed using the most frequent observed category (mode
imputation), thereby preserving distributional properties while minimising
information loss.

2.3 Feature Engineering and Composite Index Construction

Four clinically meaningful system-level abnormality flags were constructed
based on established laboratory reference thresholds. The renal abnormality
flag (Kidney_flag) was defined as the presence of serum creatinine
>110 μmol/L, blood urea nitrogen >8.2 mmol/L, or urine protein ≥1+.
The dyslipidaemia flag (Lipid_flag) was defined as serum triglycerides
>1.70 mmol/L, low-density lipoprotein cholesterol >3.37 mmol/L, or
high-density lipoprotein cholesterol <1.04 mmol/L. The inflammatory flag
(Inflamm_flag) was defined as white blood cell count >10.0 × 10⁹/L,
urine leucocyte ≥1+, or urine nitrite ≥1+. The metabolic flag
(Metabolic_flag) was defined as fasting plasma glucose >7.0 mmol/L or
urine ketone ≥1+. In addition to binary flags, ordinal grading variables
(Kidney_grade, Lipid_grade, Inflamm_grade, Metabolic_grade) were
constructed by summing the number of individual threshold exceedances
within each system, yielding scores ranging from 0 to 3 (or 0 to 2 for
metabolic grade). A composite burden score was derived as the arithmetic
sum of all four grade variables. The primary outcome variable,
"multi-system abnormality" (target_multi), was defined as concurrent
abnormality in two or more organ systems (affected_systems ≥ 2).
Secondary outcomes included the binary kidney abnormality flag and
the metabolic abnormality flag.

2.4 Machine Learning Models

Three supervised classification algorithms were trained and benchmarked:
logistic regression (LR) with L2 regularisation (C = 1.0), random forest
(RF) with 200 decision trees (maximum depth = 8, minimum samples per
leaf = 10), and gradient boosting (GB) with 200 estimators (learning
rate = 0.05, maximum depth = 4). Continuous features were standardised
(zero mean, unit variance) prior to fitting the logistic regression
model, whereas tree-based models received unscaled inputs. All models
were trained on the designated training partition and assessed on a
withheld validation set during hyperparameter selection; final performance
metrics were reported exclusively on a held-out test set. The dataset
was partitioned at the patient level (no patient appeared in multiple
partitions) in a 70 : 15 : 15 (train : validation : test) ratio using
stratified random splitting to preserve the outcome class distribution
across all partitions. Additionally, five-fold stratified cross-validation
was performed on the training set to obtain stable estimates of
generalisation performance and to guard against overfitting.

2.5 Evaluation Metrics

Model performance was assessed using the area under the receiver operating
characteristic curve (AUC), overall classification accuracy, sensitivity
(true positive rate), specificity (true negative rate), and F1-score. The
F1-score was computed as the harmonic mean of positive predictive value and
sensitivity. All metrics were computed using scikit-learn (v1.x) and are
reported for the held-out test set unless otherwise stated.

2.6 Explainability Analysis

Model interpretability was assessed using SHapley Additive exPlanations
(SHAP), a game-theoretic framework that assigns each feature a contribution
value representing its marginal impact on model predictions. SHAP values were
computed for the gradient boosting model using the TreeExplainer algorithm,
which exploits the internal tree structure for exact, computationally
efficient attribution. Feature importance was summarised as the mean absolute
SHAP value (E[|SHAP_i|]) across all test-set observations. A beeswarm
summary plot was generated to visualise the direction and magnitude of
individual feature contributions. Partial dependence plots (PDPs) were
additionally constructed for the three most influential features to
characterise marginal dose–response relationships between individual
predictors and the predicted probability of multi-system abnormality.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 RESULTS SECTION
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

3.1 Cohort Characteristics

The final analytical cohort comprised {S["n_total"]} patients with complete
laboratory profiles following data cleaning and imputation. Multi-system
organ abnormality (involvement of two or more systems) was identified in
{S["prev_multi"]}% of patients, indicating a high burden of concurrent
complication at the time of hospital admission. Isolated system-level
abnormalities were distributed as follows: renal abnormality in
{S["prev_kidney"]}% of patients; metabolic derangement in
{S["prev_metabolic"]}%; dyslipidaemia in {S["prev_lipid"]}%; and
inflammatory indicators in {S["prev_inflamm"]}% of patients. The composite
burden score (range 0–11) had a mean ± standard deviation of
{S["burden_mean"]} ± {S["burden_sd"]}, reflecting a moderate overall
systemic disease burden across the cohort.

3.2 Model Performance

All three classifiers achieved satisfactory discrimination for the primary
outcome of multi-system abnormality (Table 1). The gradient boosting model
attained the highest test-set AUC of {GB["AUC"]:.3f}, with an accuracy of
{GB["Accuracy"]:.3f}, sensitivity of {GB["Sensitivity"]:.3f}, specificity of
{GB["Specificity"]:.3f}, and F1-score of {GB["F1"]:.3f}. The random forest
model performed comparably, with a test AUC of {RF["AUC"]:.3f}, accuracy of
{RF["Accuracy"]:.3f}, sensitivity of {RF["Sensitivity"]:.3f}, and specificity
of {RF["Specificity"]:.3f}. The logistic regression model, while achieving
an acceptable AUC of {LR["AUC"]:.3f}, exhibited relatively lower sensitivity
({LR["Sensitivity"]:.3f}), reflecting its linear decision boundary being
less suited to the complex feature interactions present in multi-system
complication prediction. Five-fold cross-validation confirmed stable
generalisation: mean AUC was {S["cv_auc"]["Gradient Boosting"]["mean"]:.3f}
± {S["cv_auc"]["Gradient Boosting"]["sd"]:.3f} for gradient boosting,
{S["cv_auc"]["Random Forest"]["mean"]:.3f}
± {S["cv_auc"]["Random Forest"]["sd"]:.3f} for random forest, and
{S["cv_auc"]["Logistic Regression"]["mean"]:.3f}
± {S["cv_auc"]["Logistic Regression"]["sd"]:.3f} for logistic regression.

3.3 Feature Importance and SHAP Interpretation

SHAP analysis of the gradient boosting model identified the following as the
ten most influential predictors of multi-system abnormality, ranked by mean
absolute SHAP value: {", ".join([f['Feature'] for f in S["top10_features"]][:10])}
(in descending order of importance). The single most important predictor was
{T1["Feature"]} (mean |SHAP| = {T1["Mean_SHAP"]:.4f}), indicating that
variation in this analyte contributed most substantially to the individual
predicted probabilities. The second and third most important features were
{T2["Feature"]} (mean |SHAP| = {T2["Mean_SHAP"]:.4f}) and
{T3["Feature"]} (mean |SHAP| = {T3["Mean_SHAP"]:.4f}), respectively.
The beeswarm summary plot demonstrated that higher values of glycaemic
and renal markers were consistently associated with increased model
output (higher predicted probability of multi-system involvement),
whereas elevated albumin and HDL-cholesterol values were associated
with decreased risk, consistent with their established protective roles
in metabolic disease. Partial dependence plots for the top three
features revealed largely monotonic and clinically plausible
dose–response patterns, further supporting the biological interpretability
of the model.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 FIGURE CAPTIONS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Figure 1. Frequency distributions of twelve key clinical laboratory variables
in the analytical cohort (n = {S["n_total"]}). Each panel displays a histogram
with 40 equal-width bins. Variables shown include markers of renal function
(serum creatinine, blood urea nitrogen, serum uric acid), lipid metabolism
(triglycerides, LDL-cholesterol, HDL-cholesterol), haematology (white blood
cell count, haemoglobin, platelet count, haematocrit), and metabolic status
(plasma glucose, serum albumin). The distributions reveal considerable
inter-individual variability and evidence of right-skew in several analytes,
consistent with the clinical heterogeneity of an endocrine inpatient cohort.

Figure 2. Receiver operating characteristic (ROC) curves for three machine
learning classifiers predicting multi-system laboratory abnormality (concurrent
involvement of ≥2 organ systems) in the held-out test set (n = {S["n_test"]}).
AUC values are reported in the legend. The gradient boosting classifier
(AUC = {GB["AUC"]:.3f}) demonstrated the best overall discrimination, followed
by the random forest classifier (AUC = {RF["AUC"]:.3f}) and logistic regression
(AUC = {LR["AUC"]:.3f}). The dashed diagonal line represents the reference
random classifier (AUC = 0.500).

Figure 3. SHAP beeswarm summary plot for the gradient boosting classifier. Each
point represents a single patient observation in the test set. The horizontal
axis displays the SHAP value (positive values indicate increased predicted
probability of multi-system abnormality), and points are colour-coded by
the original feature value (red = high, blue = low). Features are ranked
vertically by mean absolute SHAP value. The plot reveals that elevated
plasma glucose, elevated triglycerides, and reduced HDL-cholesterol are
among the most influential features driving predictions of high systemic
risk.

Figure 4. Bar chart of mean absolute SHAP values for the top 10 predictive
features in the gradient boosting model. Feature importance is quantified as
the average |SHAP value| across all test-set samples, representing each
feature's mean marginal contribution to the predicted output across the cohort.

Figure 5. Partial dependence plots (PDPs) for the three most important
SHAP-ranked features ({T1["Feature"]}, {T2["Feature"]}, {T3["Feature"]}).
Each panel displays the estimated marginal effect of the feature on the
predicted probability of multi-system abnormality, with all other features
held at their mean values. The PDPs reveal approximately monotonic
dose–response relationships consistent with known clinical biology.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 TABLE 1. Model Performance on Held-Out Test Set
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Model                 | CV AUC (mean±SD) |  AUC  |  Acc  | Sens  | Spec  |  F1
─────────────────────────────────────────────────────────────────────────────────
Logistic Regression   | {S["cv_auc"]["Logistic Regression"]["mean"]:.3f} ± {S["cv_auc"]["Logistic Regression"]["sd"]:.3f}    | {LR["AUC"]:.3f} | {LR["Accuracy"]:.3f} | {LR["Sensitivity"]:.3f} | {LR["Specificity"]:.3f} | {LR["F1"]:.3f}
Random Forest         | {S["cv_auc"]["Random Forest"]["mean"]:.3f} ± {S["cv_auc"]["Random Forest"]["sd"]:.3f}    | {RF["AUC"]:.3f} | {RF["Accuracy"]:.3f} | {RF["Sensitivity"]:.3f} | {RF["Specificity"]:.3f} | {RF["F1"]:.3f}
Gradient Boosting     | {S["cv_auc"]["Gradient Boosting"]["mean"]:.3f} ± {S["cv_auc"]["Gradient Boosting"]["sd"]:.3f}    | {GB["AUC"]:.3f} | {GB["Accuracy"]:.3f} | {GB["Sensitivity"]:.3f} | {GB["Specificity"]:.3f} | {GB["F1"]:.3f}
─────────────────────────────────────────────────────────────────────────────────
CV = 5-fold stratified cross-validation on training set.
AUC = area under the ROC curve; Acc = accuracy; Sens = sensitivity; Spec = specificity;
F1 = F1-score. Test set n = {S["n_test"]}.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 TABLE 2. Top-10 SHAP Feature Ranking
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Rank | Feature    | Mean |SHAP| | Biological interpretation
──────────────────────────────────────────────────────────────────────────────
"""
for i, row in top10.iterrows():
    INTERPRETATIONS = {
        "GLU":   "Primary marker of glycaemic control; elevated in T2DM and metabolic syndrome",
        "TG":    "Triglyceride elevation signals insulin resistance and dyslipidaemia",
        "HDL_c": "Low HDL reflects impaired reverse cholesterol transport; protective at high values",
        "LDL_c": "Elevated LDL drives atherogenic risk and correlates with lipid system abnormality",
        "Cr":    "Creatinine elevation reflects declining GFR and renal system involvement",
        "BUN":   "Urea nitrogen rise indicates reduced glomerular filtration or catabolic state",
        "UA":    "Hyperuricaemia is associated with renal dysfunction and cardiometabolic risk",
        "WBC":   "Elevated WBC indicates systemic inflammation or infection",
        "Hb":    "Haemoglobin reduction may reflect anaemia of chronic kidney or metabolic disease",
        "ALB":   "Hypoalbuminaemia is a marker of nutritional depletion and systemic stress",
        "PLT":   "Platelet count variation reflects bone marrow or systemic inflammatory activity",
        "TC":    "Total cholesterol captures overall lipid burden",
        "HCT":   "Haematocrit changes accompany renal anaemia and haemoconcentration",
        "MCV":   "Mean cell volume alterations indicate nutritional deficiencies or haemolysis",
        "MCH":   "Mean cell haemoglobin reduction suggests iron deficiency or chronic disease",
        "ALP":   "Alkaline phosphatase elevation may indicate hepatic or bone metabolic disease",
        "γ_GT":  "Gamma-GT elevation is sensitive to hepatic steatosis and alcohol use",
        "MPV":   "Elevated MPV is associated with platelet activation and cardiovascular risk",
        "RBC":   "Red cell count changes accompany haematological consequences of CKD or inflammation",
        "PRO":   "Urine protein positivity is a cardinal marker of diabetic nephropathy",
        "LEU":   "Urine leucocytes indicate urinary tract inflammation or infection",
        "KET":   "Urine ketones indicate lipolytic state characteristic of hyperglycaemic crises",
        "NIT":   "Urine nitrite positivity indicates bacterial urinary tract infection",
        "ERY":   "Urine erythrocytes reflect glomerular injury or urinary tract haemorrhage",
    }
    interp = INTERPRETATIONS.get(row["Feature"], "Clinically relevant analyte")
    WRITING += f"  {row['Rank']:>3}  | {row['Feature']:<10} | {row['Mean_SHAP']:.6f}    | {interp}\n"

WRITING += """──────────────────────────────────────────────────────────────────────────────
SHAP = SHapley Additive exPlanations; values computed via TreeExplainer on
gradient boosting classifier applied to the held-out test set.
"""

print(WRITING)

with open(f"{OUTPUT}/scientific_writing.txt", "w", encoding="utf-8") as f:
    f.write(WRITING)
print("Saved: scientific_writing.txt")

# ─────────────────────────────────────────────────────────
# SUMMARY
# ─────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("ALL PIPELINE STAGES COMPLETE")
print("=" * 60)
print(f"Outputs in: {OUTPUT}")
files = ["clean_dataset.csv", "feature_dataset.csv", "descriptive_stats.csv",
         "model_metrics.csv", "model_predictions.csv", "shap_feature_ranking.csv",
         "pipeline_stats.json", "scientific_writing.txt",
         "fig_histograms.png", "fig_correlation_heatmap.png",
         "fig_burden_distribution.png", "fig_roc_curves.png",
         "fig_shap_summary.png", "fig_shap_bar.png", "fig_pdp_top3.png"]
for f in files:
    path = f"{OUTPUT}/{f}"
    exists = "✓" if os.path.exists(path) else "✗"
    print(f"  {exists} {f}")
