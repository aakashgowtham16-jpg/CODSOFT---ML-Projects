"""
TASK 2: CREDIT CARD FRAUD DETECTION
CodSoft ML Internship
=====================
Dataset: https://www.kaggle.com/datasets/kartik2112/fraud-detection
Files  : fraudTrain.csv  and  fraudTest.csv

HOW TO RUN:
  1. pip install pandas numpy scikit-learn matplotlib seaborn
  2. Place fraudTrain.csv and fraudTest.csv in same folder as this script
  3. python task2_credit_card_fraud.py
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, average_precision_score,
    roc_curve, precision_recall_curve,
    f1_score, precision_score, recall_score,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

# ============================================================
print("=" * 60)
print("  TASK 2 — CREDIT CARD FRAUD DETECTION")
print("=" * 60)

# ============================================================
# 1. LOAD DATASET
# ============================================================
try:
    print("\n  Loading fraudTrain.csv ...")
    train_df = pd.read_csv("fraudTrain.csv")
    print("  Loading fraudTest.csv  ...")
    test_df  = pd.read_csv("fraudTest.csv")
    USE_REAL = True
    print(f"  Train rows : {len(train_df):,}")
    print(f"  Test  rows : {len(test_df):,}")

except FileNotFoundError:
    print("\n  NOTE: CSV files not found. Using synthetic data.")
    print("  Place fraudTrain.csv + fraudTest.csv in this folder")
    print("  to use the real Kaggle dataset.\n")
    USE_REAL = False

# ============================================================
# 2. PREPROCESS REAL DATASET
# ============================================================
def preprocess(df):
    df = df.copy()
    df["trans_date_trans_time"] = pd.to_datetime(
        df["trans_date_trans_time"], errors="coerce")
    df["hour"]      = df["trans_date_trans_time"].dt.hour
    df["dayofweek"] = df["trans_date_trans_time"].dt.dayofweek
    df["month"]     = df["trans_date_trans_time"].dt.month
    df["dob"]       = pd.to_datetime(df["dob"], errors="coerce")
    df["age"]       = (pd.Timestamp("2020-01-01") - df["dob"]).dt.days // 365
    df["distance_km"] = np.sqrt(
        (df["lat"] - df["merch_lat"]) ** 2 +
        (df["long"] - df["merch_long"]) ** 2) * 111
    df["amt_log"] = np.log1p(df["amt"])
    le = LabelEncoder()
    for col in ["category", "gender", "state"]:
        if col in df.columns:
            df[col] = le.fit_transform(df[col].astype(str))
    feature_cols = [
        "amt", "amt_log", "category", "gender", "city_pop",
        "lat", "long", "merch_lat", "merch_long",
        "distance_km", "hour", "dayofweek", "month", "age", "state",
    ]
    feature_cols = [c for c in feature_cols if c in df.columns]
    return df[feature_cols + ["is_fraud"]], feature_cols

if USE_REAL:
    print("\n  Engineering features ...")
    train_clean, feature_cols = preprocess(train_df)
    test_clean,  _            = preprocess(test_df)
    X_train = train_clean[feature_cols].fillna(0)
    y_train = train_clean["is_fraud"]
    X_test  = test_clean[feature_cols].fillna(0)
    y_test  = test_clean["is_fraud"]
    MAX_TRAIN = 200_000
    if len(X_train) > MAX_TRAIN:
        idx = np.random.RandomState(42).choice(len(X_train), MAX_TRAIN, replace=False)
        X_train = X_train.iloc[idx]
        y_train = y_train.iloc[idx]
        print(f"  (Sampled {MAX_TRAIN:,} rows for speed)")

else:
    from sklearn.model_selection import train_test_split
    np.random.seed(42)
    feature_cols = [
        "amt", "amt_log", "category", "gender", "city_pop",
        "lat", "long", "merch_lat", "merch_long",
        "distance_km", "hour", "dayofweek", "month", "age", "state",
    ]
    N_LEGIT, N_FRAUD = 5000, 150
    def make_rows(n, fraud=False):
        offset = 3.0 if fraud else 0.0
        rows = np.random.randn(n, len(feature_cols)) * 1.5 + offset
        amt  = np.random.exponential(200 if fraud else 60, n)
        rows[:, 0] = amt
        rows[:, 1] = np.log1p(amt)
        return rows
    X_all = np.vstack([make_rows(N_LEGIT), make_rows(N_FRAUD, True)])
    y_all = np.array([0]*N_LEGIT + [1]*N_FRAUD)
    perm  = np.random.permutation(len(y_all))
    X_all, y_all = X_all[perm], y_all[perm]
    X_train, X_test, y_train, y_test = train_test_split(
        X_all, y_all, test_size=0.25, stratify=y_all, random_state=42)
    X_train = pd.DataFrame(X_train, columns=feature_cols)
    X_test  = pd.DataFrame(X_test,  columns=feature_cols)
    y_train = pd.Series(y_train)
    y_test  = pd.Series(y_test)

print(f"\n  Train : {len(X_train):,} | Fraud = {y_train.sum()} ({y_train.mean()*100:.2f}%)")
print(f"  Test  : {len(X_test):,}  | Fraud = {y_test.sum()}  ({y_test.mean()*100:.2f}%)")

# ============================================================
# 3. SCALE + CLASS WEIGHT
# ============================================================
scaler      = StandardScaler()
X_train_sc  = scaler.fit_transform(X_train)
X_test_sc   = scaler.transform(X_test)
fraud_ratio = max(1, int((y_train == 0).sum() / max(y_train.sum(), 1)))
class_w     = {0: 1, 1: fraud_ratio}
print(f"\n  Fraud class weight = {fraud_ratio}x")

# ============================================================
# 4. TRAIN MODELS
# ============================================================
models = {
    "Logistic Regression": LogisticRegression(
        class_weight=class_w, max_iter=1000, C=0.1, solver="lbfgs"),
    "Decision Tree": DecisionTreeClassifier(
        class_weight=class_w, max_depth=8, min_samples_leaf=10, random_state=42),
    "Random Forest": RandomForestClassifier(
        class_weight=class_w, n_estimators=200, max_depth=10,
        min_samples_leaf=10, n_jobs=-1, random_state=42),
}

print("\n" + "-" * 60)
print("  TRAINING & EVALUATION")
print("-" * 60)

results = {}
for name, clf in models.items():
    print(f"\n  Training {name} ...", end=" ", flush=True)
    clf.fit(X_train_sc, y_train)
    y_pred = clf.predict(X_test_sc)
    y_prob = clf.predict_proba(X_test_sc)[:, 1]
    roc  = roc_auc_score(y_test, y_prob)
    pr   = average_precision_score(y_test, y_prob)
    rec  = recall_score(y_test, y_pred, zero_division=0)
    prec = precision_score(y_test, y_pred, zero_division=0)
    f1   = f1_score(y_test, y_pred, zero_division=0)
    results[name] = dict(ROC_AUC=round(roc,4), PR_AUC=round(pr,4),
        Recall=round(rec,4), Precision=round(prec,4), F1=round(f1,4),
        clf=clf, y_pred=y_pred, y_prob=y_prob)
    print("done")
    print(f"    ROC-AUC   : {roc:.4f}")
    print(f"    PR-AUC    : {pr:.4f}")
    print(f"    Recall    : {rec:.4f}  <- catch all frauds")
    print(f"    Precision : {prec:.4f}")
    print(f"    F1        : {f1:.4f}")

# ============================================================
# 5. BEST MODEL + THRESHOLD TUNING
# ============================================================
best_name = max(results, key=lambda k: results[k]["ROC_AUC"])
br        = results[best_name]
print(f"\n  Best Model --> {best_name}")
prec_c, rec_c, thresholds = precision_recall_curve(y_test, br["y_prob"])
f1_arr       = 2 * prec_c * rec_c / (prec_c + rec_c + 1e-8)
best_thresh  = thresholds[np.argmax(f1_arr[:-1])]
y_pred_tuned = (br["y_prob"] >= best_thresh).astype(int)
print(f"  Optimal Threshold : {best_thresh:.3f}")
print("\n  Classification Report:")
print(classification_report(y_test, y_pred_tuned,
                            target_names=["Legit", "Fraud"], zero_division=0))

# ============================================================
# 6. BUSINESS IMPACT
# ============================================================
cm = confusion_matrix(y_test, y_pred_tuned)
TN, FP, FN, TP = cm.ravel()
cost_model    = FP * 10 + FN * 500
cost_no_model = int(y_test.sum()) * 500
savings       = cost_no_model - cost_model
print("  Business Impact:")
print(f"    Caught frauds (TP) : {TP}")
print(f"    Missed frauds (FN) : {FN}")
print(f"    Cost with model    : ${cost_model:,.0f}")
print(f"    Cost without model : ${cost_no_model:,.0f}")
print(f"    Estimated savings  : ${savings:,.0f}")

# ============================================================
# 7. VISUALISATION
# ============================================================
rf_imp = pd.Series(results["Random Forest"]["clf"].feature_importances_,
                   index=feature_cols).nlargest(12)

fig = plt.figure(figsize=(16, 10))
fig.suptitle("Task 2 — Credit Card Fraud Detection", fontsize=15, fontweight="bold")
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
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Legit","Fraud"],
            yticklabels=["Legit","Fraud"], ax=ax_cm)
ax_cm.set_title(f"Confusion Matrix\n({best_name})")
ax_cm.set_ylabel("Actual")
ax_cm.set_xlabel("Predicted")

ax_pr = fig.add_subplot(gs[1, :2])
ax_pr.plot(rec_c, prec_c, color="#E91E63", linewidth=2)
ax_pr.set_xlabel("Recall")
ax_pr.set_ylabel("Precision")
ax_pr.set_title(f"Precision-Recall Curve — {best_name}")
ax_pr.grid(alpha=0.3)

ax_fi = fig.add_subplot(gs[1, 2])
rf_imp.plot(kind="barh", ax=ax_fi, color="#FF9800")
ax_fi.set_title("Top Features (Random Forest)")
ax_fi.set_xlabel("Importance")
ax_fi.invert_yaxis()

plt.savefig("task2_fraud_detection.png", dpi=150, bbox_inches="tight")
plt.close()
print("\n  Chart saved --> task2_fraud_detection.png")
print("=" * 60)
print("  TASK 2 COMPLETE")
print("=" * 60)
