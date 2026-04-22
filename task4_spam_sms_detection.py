"""
TASK 4: SPAM SMS DETECTION
CodSoft ML Internship
======================
Dataset: https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset
File   : spam.csv

HOW TO RUN:
  1. pip install pandas numpy scikit-learn matplotlib seaborn
  2. Place spam.csv in same folder as this script
  3. python task4_spam_sms_detection.py
"""

import pandas as pd
import numpy as np
import re
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import ComplementNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, roc_curve,
    f1_score, precision_score, recall_score, accuracy_score,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

# ============================================================
print("=" * 60)
print("  TASK 4 — SPAM SMS DETECTION")
print("=" * 60)

# ============================================================
# 1. LOAD DATASET
# ============================================================
try:
    df = pd.read_csv("spam.csv", encoding="latin-1")
    # Keep only the label and message columns
    df = df.iloc[:, :2]
    df.columns = ["label", "message"]
    USE_REAL = True
    print(f"\n  Loaded spam.csv  ({len(df):,} messages)")

except FileNotFoundError:
    print("\n  NOTE: spam.csv not found. Using synthetic data.")
    print("  Download from: https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset")
    print("  Place spam.csv in same folder as this script.\n")
    USE_REAL = False

if not USE_REAL:
    ham_messages = [
        "Hey are you coming to the party tonight?",
        "I will call you later when I am free.",
        "Can you pick up some milk on your way home?",
        "The meeting has been rescheduled to 3pm tomorrow.",
        "Happy birthday! Hope you have a wonderful day.",
        "Did you watch the match last night? It was amazing!",
        "I am running 10 minutes late please wait for me.",
        "Thanks for your help yesterday really appreciate it.",
        "Let me know when you reach home safely.",
        "We are having dinner at 8pm are you joining us?",
        "Your package has been delivered to your doorstep.",
        "Can we meet at the coffee shop at 5pm?",
        "Good morning! Hope you slept well.",
        "Please send me the document when you get a chance.",
        "The exam results will be out on Friday.",
        "I am going to the gym back in an hour.",
        "Do not forget about mom's birthday next week.",
        "Just finished the assignment finally!",
        "Are you free this weekend for a movie?",
        "The bus is delayed by 20 minutes.",
        "I booked the tickets for Saturday.",
        "Can you call me when you are done with work?",
        "The project is almost complete just final review left.",
        "Dinner was great! Thanks for having us.",
        "I will be at the library all afternoon studying.",
        "Need to talk to you about something important.",
        "Just saw your message sorry for the late reply.",
        "The weather is beautiful today let us go for a walk.",
        "Please confirm your attendance for the event.",
        "I sent you the report via email please check.",
        "Class is cancelled today professor is sick.",
        "My phone battery is about to die will call later.",
        "Did you get my last message network was bad.",
        "The new restaurant downtown is really good.",
        "I will be there in 5 minutes.",
    ]
    spam_messages = [
        "WINNER! You have been selected for a FREE prize. Call now to claim.",
        "Congratulations! You won a 1000 gift card. Click here to redeem NOW.",
        "FREE entry into our weekly draw to win an iPhone. Text WIN to 87121.",
        "URGENT: Your account has been compromised. Verify NOW at the link.",
        "You have won a free holiday! To claim call 09061743810 now!",
        "SIX chances to win CASH! From 100 to 20000. Text CASH to 87575",
        "IMPORTANT: Your mobile number has won 500 prize. Call now.",
        "Ringtone Club: Get the latest tones for 4.50 per week. Text STOP to quit.",
        "FREE MESSAGE: Congrats you have been selected as our valued customer.",
        "CLAIM your 200 award NOW. Limited time offer. Reply CLAIM to 87121.",
        "Win a brand new iPod every week! Just text APPLE to 69911 now!",
        "Your loan is approved for 5000. Call us now at 08000930705.",
        "DOUBLE your money with our exclusive investment scheme. Call now.",
        "You are a winner of our monthly lottery draw. Reply to collect prize.",
        "FREE: Get the latest celebrity gossip to your phone daily. Reply YES.",
        "Urgent! Your SIM will expire unless you call immediately.",
        "Text CASH to 84484 to enter our 10000 prize draw every week!",
        "We tried to contact you about your car warranty. Call back now!",
        "FINAL NOTICE: You owe money. Pay immediately to avoid legal action.",
        "Earn 1000 per week from home! No experience needed. Call now!",
        "Your account has been suspended. Verify immediately.",
        "Win a FREE laptop! Just take our quick survey. Click the link now.",
        "Exclusive deal just for you! 80 percent off today only. Buy now!",
        "Your number was randomly selected. You have won a 250 voucher!",
        "Hot deal waiting for you! Click now to claim your reward!",
    ]
    np.random.seed(42)
    messages = ham_messages * 20 + spam_messages * 10
    labels   = ["ham"] * (len(ham_messages)*20) + ["spam"] * (len(spam_messages)*10)
    idx      = np.random.permutation(len(messages))
    df = pd.DataFrame({
        "label":   [labels[i] for i in idx],
        "message": [messages[i] for i in idx],
    })
    print(f"  Synthetic dataset: {len(df):,} messages")

# ============================================================
# 2. EDA
# ============================================================
print(f"\n  Label counts:")
print(df["label"].value_counts().to_string())
print(f"  Spam rate : {(df['label']=='spam').mean()*100:.1f}%")
df["msg_length"] = df["message"].apply(len)
df["word_count"] = df["message"].apply(lambda x: len(x.split()))

# ============================================================
# 3. PREPROCESS TEXT
# ============================================================
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " url ", text)
    text = re.sub(r"\d+", " num ", text)
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

df["clean_msg"] = df["message"].apply(clean_text)
df["label_enc"] = (df["label"] == "spam").astype(int)

X = df["clean_msg"]
y = df["label_enc"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42)
print(f"\n  Train : {len(X_train):,} | Test : {len(X_test):,}")
print(f"  Spam in test : {y_test.sum()}")

# ============================================================
# 4. BUILD PIPELINES
# ============================================================
tfidf_params = dict(
    ngram_range=(1, 2),
    max_features=10_000,
    sublinear_tf=True,
    strip_accents="unicode",
)

models = {
    "Naive Bayes": Pipeline([
        ("tfidf", TfidfVectorizer(**tfidf_params)),
        ("clf",   ComplementNB(alpha=0.1)),
    ]),
    "Logistic Regression": Pipeline([
        ("tfidf", TfidfVectorizer(**tfidf_params)),
        ("clf",   LogisticRegression(C=5.0, max_iter=1000, solver="lbfgs")),
    ]),
    "LinearSVC": Pipeline([
        ("tfidf", TfidfVectorizer(**tfidf_params)),
        ("clf",   LinearSVC(C=1.0, max_iter=2000)),
    ]),
}

# ============================================================
# 5. TRAIN & EVALUATE
# ============================================================
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

print("\n" + "-" * 60)
print("  TRAINING & EVALUATION  (5-Fold CV)")
print("-" * 60)

results = {}
for name, pipeline in models.items():
    cv_f1 = cross_val_score(pipeline, X_train, y_train,
                            cv=cv, scoring="f1", n_jobs=-1)
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    if hasattr(pipeline.named_steps["clf"], "predict_proba"):
        y_prob = pipeline.predict_proba(X_test)[:, 1]
    else:
        raw   = pipeline.decision_function(X_test)
        y_prob = (raw - raw.min()) / (raw.max() - raw.min() + 1e-8)

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec  = recall_score(y_test, y_pred, zero_division=0)
    f1   = f1_score(y_test, y_pred, zero_division=0)
    roc  = roc_auc_score(y_test, y_prob)

    results[name] = dict(
        CV_F1=f"{cv_f1.mean():.4f}+-{cv_f1.std():.4f}",
        Accuracy=round(acc,4), Precision=round(prec,4),
        Recall=round(rec,4), F1=round(f1,4), ROC_AUC=round(roc,4),
        pipeline=pipeline, y_pred=y_pred, y_prob=y_prob)

    print(f"\n  {name}")
    print(f"    CV F1 (5-fold) : {cv_f1.mean():.4f} +- {cv_f1.std():.4f}")
    print(f"    Accuracy       : {acc:.4f}")
    print(f"    Precision      : {prec:.4f}  <- avoid blocking real msgs")
    print(f"    Recall         : {rec:.4f}  <- catch all spam")
    print(f"    F1             : {f1:.4f}")
    print(f"    ROC-AUC        : {roc:.4f}")

# ============================================================
# 6. BEST MODEL
# ============================================================
best_name = max(results, key=lambda k: results[k]["F1"])
br        = results[best_name]
print(f"\n  Best Model --> {best_name}")
print("\n  Classification Report:")
print(classification_report(y_test, br["y_pred"],
                            target_names=["Ham (Legit)", "Spam"], zero_division=0))

# ============================================================
# 7. TOP SPAM / HAM WORDS
# ============================================================
best_pipe     = br["pipeline"]
tfidf_vec     = best_pipe.named_steps["tfidf"]
clf           = best_pipe.named_steps["clf"]
feature_names = np.array(tfidf_vec.get_feature_names_out())

if hasattr(clf, "coef_"):
    coefs = clf.coef_.ravel() if clf.coef_.ndim > 1 else clf.coef_
    top_spam        = feature_names[np.argsort(coefs)[-15:][::-1]]
    top_ham         = feature_names[np.argsort(coefs)[:15]]
    top_spam_scores = np.sort(coefs)[-15:][::-1]
    top_ham_scores  = np.abs(np.sort(coefs)[:15])
else:
    top_spam = top_ham = np.array([])
    top_spam_scores = top_ham_scores = np.array([])

# ============================================================
# 8. LIVE SPAM DETECTOR
# ============================================================
def detect_spam(message):
    clean = clean_text(message)
    if hasattr(best_pipe.named_steps["clf"], "predict_proba"):
        prob = best_pipe.predict_proba([clean])[0, 1]
    else:
        score = best_pipe.decision_function([clean])[0]
        prob  = 1 / (1 + np.exp(-score))
    verdict = "SPAM" if prob > 0.5 else "HAM (Legit)"
    return {"spam_prob": round(float(prob), 4), "verdict": verdict}

print("\n" + "-" * 60)
print("  LIVE SPAM DETECTOR DEMO")
print("-" * 60)
demo_msgs = [
    "Hey are you coming to class today?",
    "WINNER! You have been selected for a FREE prize. Call now!",
    "Can you please send me the notes from yesterday?",
    "Congratulations you won 1000 gift card click here now!",
    "I will meet you at the library at 4pm.",
    "URGENT: Your bank account needs immediate verification.",
]
for msg in demo_msgs:
    r = detect_spam(msg)
    print(f"  [{r['verdict']}]  prob={r['spam_prob']:.3f}  ->  \"{msg[:55]}\"")

# ============================================================
# 9. VISUALISATION
# ============================================================
cm = confusion_matrix(y_test, br["y_pred"])

fig = plt.figure(figsize=(16, 11))
fig.suptitle("Task 4 — Spam SMS Detection", fontsize=15, fontweight="bold")
gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.42, wspace=0.35)
colors_map = {"Naive Bayes": "#2196F3",
              "Logistic Regression": "#4CAF50",
              "LinearSVC": "#FF5722"}

# ROC Curves
ax_roc = fig.add_subplot(gs[0, :2])
for name, res in results.items():
    fpr, tpr, _ = roc_curve(y_test, res["y_prob"])
    ax_roc.plot(fpr, tpr, color=colors_map[name],
                label=f'{name} (AUC={res["ROC_AUC"]:.3f})', linewidth=2)
ax_roc.plot([0,1],[0,1], "k--", linewidth=0.8)
ax_roc.set_xlabel("False Positive Rate")
ax_roc.set_ylabel("True Positive Rate")
ax_roc.set_title("ROC Curves — All Models")
ax_roc.legend(fontsize=9)
ax_roc.grid(alpha=0.3)

# Confusion Matrix
ax_cm = fig.add_subplot(gs[0, 2])
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Ham","Spam"],
            yticklabels=["Ham","Spam"], ax=ax_cm)
ax_cm.set_title(f"Confusion Matrix\n({best_name})")
ax_cm.set_ylabel("Actual")
ax_cm.set_xlabel("Predicted")

# Top Spam Words
ax_spam = fig.add_subplot(gs[1, 0])
if len(top_spam) > 0:
    pd.Series(top_spam_scores, index=top_spam).plot(
        kind="barh", ax=ax_spam, color="#FF5722")
    ax_spam.set_title("Top Spam Indicator Words")
    ax_spam.set_xlabel("Weight")
    ax_spam.invert_yaxis()

# Top Ham Words
ax_ham = fig.add_subplot(gs[1, 1])
if len(top_ham) > 0:
    pd.Series(top_ham_scores, index=top_ham).plot(
        kind="barh", ax=ax_ham, color="#4CAF50")
    ax_ham.set_title("Top Ham Indicator Words")
    ax_ham.set_xlabel("|Weight|")
    ax_ham.invert_yaxis()

# Message Length Distribution
ax_len = fig.add_subplot(gs[1, 2])
df[df.label=="ham"]["msg_length"].hist(
    ax=ax_len, bins=30, alpha=0.7, color="#4CAF50", label="Ham")
df[df.label=="spam"]["msg_length"].hist(
    ax=ax_len, bins=30, alpha=0.7, color="#FF5722", label="Spam")
ax_len.set_title("Message Length Distribution")
ax_len.set_xlabel("Character Count")
ax_len.set_ylabel("Frequency")
ax_len.legend()

plt.savefig("task4_spam_detection.png", dpi=150, bbox_inches="tight")
plt.close()
print("\n  Chart saved --> task4_spam_detection.png")
print("=" * 60)
print("  TASK 4 COMPLETE")
print("=" * 60)
