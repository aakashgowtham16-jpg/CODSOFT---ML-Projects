"""
TASK 3: CUSTOMER CHURN PREDICTION
CodSoft ML Internship
==========================================
Dataset: https://www.kaggle.com/datasets/blastchar/telco-customer-churn
File   : WA_Fn-UseC_-Telco-Customer-Churn.csv

HOW TO RUN:
  1. pip install pandas numpy scikit-learn matplotlib seaborn
  2. Place the CSV file in the same folder as this script
  3. python task3_customer_churn.py
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, roc_curve,
    f1_score, recall_score, precision_score,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

# ============================================================
print("=" * 60)
print("  TASK 3 — CUSTOMER CHURN PREDICTION")
print("=" * 60)

# ============================================================
# 1. LOAD DATASET
# ============================================================
POSSIBLE_FILES = [
    "WA_Fn-UseC_-Telco-Customer-Churn.csv",
    "telco_churn.csv",
    "churn.csv",
    "customer_churn.csv",
]

USE_REAL = False
for fname in POSSIBLE_FILES:
    try:
        df = pd.read_csv(fname)
        USE_REAL = True
        print(f"\n  Loaded: {fname}  ({len(df):,} rows)")
        break
    except FileNotFoundError:
        continue

if not USE_REAL:
    print("\n  NOTE: No churn CSV found. Using synthetic data.")
    print("  Download from: https://www.kaggle.com/datasets/blastchar/telco-customer-churn")
    print("  Place CSV in same folder as this script.\n")

# ============================================================
# 2. PREPROCESS REAL TELCO DATASET
# ============================================================
def preprocess_telco(df):
    df = df.copy()

    # Fix TotalCharges (sometimes blank string)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"].fillna(df["TotalCharges"].median(), inplace=True)

    # Drop customerID if present
    if "customerID" in df.columns:
        df.drop("customerID", axis=1, inplace=True)

    # Encode target
    df["Churn"] = (df["Churn"].astype(str).str.strip().str.lower()
                   .map({"yes": 1, "no": 0, "1": 1, "0": 0}))
    df["Churn"].fillna(0, inplace=True)

    # Encode binary yes/no columns
    yes_no_cols = [c for c in df.columns
                   if df[c].dtype == object
                   and set(df[c].dropna().str.lower().unique()).issubset({"yes","no"})]
    for col in yes_no_cols:
        df[col] = df[col].str.lower().map({"yes": 1, "no": 0})

    # Encode remaining categoricals
    le = LabelEncoder()
    for col in df.select_dtypes(include="object").columns:
        df[col] = le.fit_transform(df[col].astype(str))

    # Derived features
    df["charges_per_tenure"] = df["TotalCharges"] / (df["tenure"] + 1)

    return df

if USE_REAL:
    df = preprocess_telco(df)
    feature_cols = [c for c in df.columns if c != "Churn"]
    X = df[feature_cols].fillna(0)
    y = df["Churn"]

else:
    # Synthetic fallback
    np.random.seed(42)
    N = 2000
    tenure          = np.random.exponential(24, N).clip(1, 72).astype(int)
    monthly_charges = np.random.uniform(20, 120, N).round(2)
    total_charges   = (tenure * monthly_charges * np.random.uniform(0.9,1.1,N)).round(2)
    contract        = np.random.choice([0,1,2], N, p=[0.55,0.25,0.20])
    tech_support    = np.random.choice([0,1], N)
    senior          = np.random.choice([0,1], N, p=[0.85,0.15])
    internet        = np.random.choice([0,1,2], N, p=[0.34,0.44,0.22])
    num_products    = np.random.choice([1,2,3,4], N, p=[0.4,0.35,0.15,0.10])

    churn_prob = (0.05
        + 0.30*(contract==0)
        - 0.15*(tenure>24)
        + 0.10*(monthly_charges>80)
        - 0.08*tech_support
        + 0.08*senior)
    churn_prob = np.clip(churn_prob, 0.02, 0.90)
    churn = (np.random.rand(N) < churn_prob).astype(int)

    feature_cols = [
        "tenure","MonthlyCharges","TotalCharges","Contract",
        "TechSupport","SeniorCitizen","InternetService","NumProducts",
    ]
    X = pd.DataFrame({
        "tenure":tenure, "MonthlyCharges":monthly_charges,
        "TotalCharges":total_charges, "Contract":contract,
        "TechSupport":tech_support, "SeniorCitizen":senior,
        "InternetService":internet, "NumProducts":num_products,
    })
    y = pd.Series(churn)

print(f"\n  Total customers : {len(X):,}")
print(f"  Churn rate      : {y.mean()*100:.1f}%")
print(f"  Churned         : {y.sum():,}")
print(f"  Retained        : {(y==0).sum():,}")

# ============================================================
# 3. TRAIN / TEST SPLIT + SCALE
# ============================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42)

scaler     = StandardScaler()
X_train_sc = pd.DataFrame(scaler.fit_transform(X_train), columns=feature_cols)
X_test_sc  = pd.DataFrame(scaler.transform(X_test),      columns=feature_cols)

print(f"\n  Train : {len(X_train):,} | Test : {len(X_test):,}")

# ============================================================
# 4. TRAIN MODELS
# ============================================================
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000, C=1.0, class_weight="balanced", random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=300, max_depth=10, class_weight="balanced",
        min_samples_leaf=5, n_jobs=-1, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=200, learning_rate=0.05, max_depth=4,
        subsample=0.8, random_state=42),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

print("\n" + "-" * 60)
print("  TRAINING + 5-FOLD CROSS VALIDATION")
print("-" * 60)

results = {}
for name, clf in models.items():
    cv_roc = cross_val_score(clf, X_train_sc, y_train,
                             cv=cv, scoring="roc_auc", n_jobs=-1)
    clf.fit(X_train_sc, y_train)
    y_pred = clf.predict(X_test_sc)
    y_prob = clf.predict_proba(X_test_sc)[:, 1]
    roc = roc_auc_score(y_test, y_prob)
    f1  = f1_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    pre = precision_score(y_test, y_pred, zero_division=0)
    results[name] = dict(
        CV_ROC=f"{cv_roc.mean():.4f}+-{cv_roc.std():.4f}",
        ROC_AUC=round(roc,4), F1=round(f1,4),
        Recall=round(rec,4), Precision=round(pre,4),
        clf=clf, y_pred=y_pred, y_prob=y_prob)
    print(f"\n  {name}")
    print(f"    CV ROC-AUC   : {cv_roc.mean():.4f} +- {cv_roc.std():.4f}")
    print(f"    Test ROC-AUC : {roc:.4f}")
    print(f"    Recall       : {rec:.4f}")
    print(f"    Precision    : {pre:.4f}")
    print(f"    F1           : {f1:.4f}")

# ============================================================
# 5. BEST MODEL
# ============================================================
best_name = max(results, key=lambda k: results[k]["ROC_AUC"])
br        = results[best_name]
print(f"\n  Best Model --> {best_name}")
print("\n  Classification Report:")
print(classification_report(y_test, br["y_pred"],
                            target_names=["Retained","Churned"], zero_division=0))

# ============================================================
# 6. BUSINESS IMPACT
# ============================================================
cm = confusion_matrix(y_test, br["y_pred"])
TN, FP, FN, TP = cm.ravel()
cost_model    = FP * 50 + FN * 500
cost_no_model = int(y_test.sum()) * 500
savings       = cost_no_model - cost_model
print("  Business Impact:")
print(f"    Caught churners (TP) : {TP}")
print(f"    Missed churners (FN) : {FN}")
print(f"    Cost with model      : ${cost_model:,.0f}")
print(f"    Cost without model   : ${cost_no_model:,.0f}")
print(f"    Estimated savings    : ${savings:,.0f}")

# ============================================================
# 7. FEATURE IMPORTANCE
# ============================================================
rf_imp = pd.Series(
    results["Random Forest"]["clf"].feature_importances_,
    index=feature_cols).nlargest(12)

# ============================================================
# 8. VISUALISATION
# ============================================================
fig = plt.figure(figsize=(16, 10))
fig.suptitle("Task 3 — Customer Churn Prediction", fontsize=15, fontweight="bold")
gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.42, wspace=0.35)
clrs = ["#2196F3", "#4CAF50", "#FF5722"]

ax_roc = fig.add_subplot(gs[0, :2])
for (name, res), c in zip(results.items(), clrs):
    fpr, tpr, _ = roc_curve(y_test, res["y_prob"])
    ax_roc.plot(fpr, tpr, color=c,
                label=f'{name} (AUC={res["ROC_AUC"]:.3f})', linewidth=2)
ax_roc.plot([0,1],[0,1], "k--", linewidth=0.8)
ax_roc.set_xlabel("False Positive Rate")
ax_roc.set_ylabel("True Positive Rate")
ax_roc.set_title("ROC Curves — All Models")
ax_roc.legend(fontsize=9)
ax_roc.grid(alpha=0.3)

ax_cm = fig.add_subplot(gs[0, 2])
sns.heatmap(cm, annot=True, fmt="d", cmap="Oranges",
            xticklabels=["Retained","Churned"],
            yticklabels=["Retained","Churned"], ax=ax_cm)
ax_cm.set_title(f"Confusion Matrix\n({best_name})")
ax_cm.set_ylabel("Actual")
ax_cm.set_xlabel("Predicted")

ax_fi = fig.add_subplot(gs[1, :2])
rf_imp.plot(kind="barh", ax=ax_fi, color="#5C6BC0")
ax_fi.set_title("Top Feature Importances (Random Forest)")
ax_fi.set_xlabel("Importance")
ax_fi.invert_yaxis()

ax_bar = fig.add_subplot(gs[1, 2])
metrics_df = pd.DataFrame({
    name: {"ROC-AUC": res["ROC_AUC"], "Recall": res["Recall"], "F1": res["F1"]}
    for name, res in results.items()}).T
metrics_df.plot(kind="bar", ax=ax_bar,
                color=["#2196F3","#4CAF50","#FF5722"],
                edgecolor="white", width=0.7)
ax_bar.set_title("Model Comparison")
ax_bar.set_ylim(0, 1)
ax_bar.set_xticklabels(["LR","RF","GBM"], rotation=0)
ax_bar.legend(fontsize=8)
ax_bar.grid(axis="y", alpha=0.3)

plt.savefig("task3_churn_prediction.png", dpi=150, bbox_inches="tight")
plt.close()
print("\n  Chart saved --> task3_churn_prediction.png")
print("=" * 60)
print("  TASK 3 COMPLETE")
print("=" * 60)
