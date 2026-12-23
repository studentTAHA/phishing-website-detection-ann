"""STEP 2: Data load -> clean -> features -> ANN train -> evaluate -> save."""
import os
import urllib.request

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from features import FEATURE_NAMES, extract_features, get_host

CSV = "PhiUSIIL_Phishing_URL_Dataset.csv"
# UCI dataset #967 ki GitHub copy (CC BY 4.0)
URL = ("https://raw.githubusercontent.com/elaaatif/DATA-MINING-PhiUSIIL-Phishing-URL/"
       "main/PhiUSIIL_Phishing_URL_Dataset.csv")

if not os.path.exists(CSV):
    print("Dataset download ho raha hai (~54 MB)...")
    urllib.request.urlretrieve(URL, CSV + ".part")
    os.replace(CSV + ".part", CSV)

# --- Load + clean ---
df = pd.read_csv(CSV, usecols=["URL", "label"])
df["host"] = df["URL"].map(get_host)
# Duplicate websites hatao, warna same site train aur test dono mein aa jati (data leakage)
df = df[df["host"] != ""].drop_duplicates("host")
print("Unique websites:", len(df))

# --- Features + labels (1 = phishing) ---
X = pd.DataFrame([extract_features(h) for h in df["host"]])[FEATURE_NAMES].values
y = (df["label"] == 0).astype(int).values   # dataset mein 0 = phishing

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

# --- Scaling: sab features ka mean 0, std 1 ---
scaler = StandardScaler().fit(X_train)       # sirf train data par fit
X_train_s, X_test_s = scaler.transform(X_train), scaler.transform(X_test)

# --- ANN (MLP): 19 inputs -> 64 -> 32 -> 16 -> 1 output ---
ann = MLPClassifier(hidden_layer_sizes=(64, 32, 16), activation="relu", solver="adam",
                    alpha=1e-4, batch_size=256, learning_rate_init=0.001,
                    max_iter=100, early_stopping=True, validation_fraction=0.1,
                    n_iter_no_change=10, random_state=42, verbose=True)
ann.fit(X_train_s, y_train)

# --- Baseline: ANN ko simple model se compare karne ke liye ---
logreg = LogisticRegression(max_iter=1000).fit(X_train_s, y_train)


def evaluate(model):
    prob = model.predict_proba(X_test_s)[:, 1]
    pred = (prob >= 0.5).astype(int)
    return {"Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred),
            "Recall": recall_score(y_test, pred),
            "F1": f1_score(y_test, pred),
            "ROC AUC": roc_auc_score(y_test, prob)}, prob, pred


ann_scores, prob, pred = evaluate(ann)
lr_scores, _, _ = evaluate(logreg)
results = pd.DataFrame([ann_scores, lr_scores], index=["ANN (MLP)", "Logistic Regression"])
print(results.round(4))

fpr, tpr, _ = roc_curve(y_test, prob)
keep = np.linspace(0, len(fpr) - 1, 200).astype(int)

joblib.dump({
    "model": ann,
    "scaler": scaler,
    "results": results,
    "confusion": confusion_matrix(y_test, pred),
    "roc": pd.DataFrame({"False positive rate": fpr[keep], "True positive rate": tpr[keep]}),
    "loss": ann.loss_curve_,
    "val": ann.validation_scores_,
    # explanation ke liye: ek "typical legitimate" website ke features
    "typical": np.median(X_train[y_train == 0], axis=0),
    "n_sites": len(df),
}, "model.joblib")
print("Saved model.joblib")
