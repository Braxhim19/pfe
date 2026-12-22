"""
Phase 1 - Etape 2 : Entrainement, validation croisee, tests d'accuracy,
taux de fausses alertes (FPR) et cout computationnel.
"""

import json
import os
import time
import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import (
    GradientBoostingClassifier,
    IsolationForest,
    RandomForestClassifier,
)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

CLEAN_DIR = "data/cleaned"
MODELS_DIR = "models"
REPORTS_DIR = "reports"
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)


def compute_metrics(y_true, y_pred, y_prob=None) -> dict:
    """Calcule Accuracy, Precision, Recall, F1, FPR (taux de fausses alertes) et ROC-AUC."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    metrics = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "false_positive_rate": round(float(fpr), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4) if y_prob is not None else None,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }
    return metrics


def train_text_log_models():
    """Entraine et evalue les modeles sur les logs unifies (auth + system + server)."""
    print("\n=== 1. ENTRAINEMENT SUR LES LOGS TEXTUELS ZERO TRUST (Auth + System + Server) ===")
    df = pd.read_csv(os.path.join(CLEAN_DIR, "zero_trust_text_logs.csv"))

    feature_cols = [
        "clean_message",
        "log_source",
        "hour",
        "is_off_hours",
        "is_external_ip",
        "is_privileged_user",
        "ip_event_frequency",
        "msg_length",
        "digit_count",
    ]
    X = df[feature_cols]
    y = df["incident_label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=1200), "clean_message"),
            ("source", OneHotEncoder(handle_unknown="ignore"), ["log_source"]),
            (
                "num",
                StandardScaler(),
                [
                    "hour",
                    "is_off_hours",
                    "is_external_ip",
                    "is_privileged_user",
                    "ip_event_frequency",
                    "msg_length",
                    "digit_count",
                ],
            ),
        ]
    )

    models = {
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
        "RandomForest": RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1),
        "GradientBoosting": GradientBoostingClassifier(n_estimators=120, random_state=42),
    }

    results = []
    best_f1 = -1.0
    best_pipe = None
    best_name = None

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for name, clf in models.items():
        pipe = Pipeline([("prep", clone(preprocessor)), ("clf", clf)])

        t0 = time.perf_counter()
        pipe.fit(X_train, y_train)
        train_time = time.perf_counter() - t0

        t1 = time.perf_counter()
        y_pred = pipe.predict(X_test)
        infer_time = time.perf_counter() - t1

        y_prob = pipe.predict_proba(X_test)[:, 1]
        cv_acc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy", n_jobs=-1)

        m = compute_metrics(y_test, y_pred, y_prob)
        m["model"] = name
        m["dataset"] = "ZeroTrust_Text_Logs"
        m["cv_accuracy_mean"] = round(float(cv_acc.mean()), 4)
        m["cv_accuracy_std"] = round(float(cv_acc.std()), 4)
        m["train_time_sec"] = round(train_time, 4)
        m["infer_time_sec"] = round(infer_time, 4)
        results.append(m)

        print(
            f"[{name:18s}] Acc={m['accuracy']:.4f} | CV_Acc={m['cv_accuracy_mean']:.4f} | "
            f"F1={m['f1_score']:.4f} | FPR={m['false_positive_rate']:.4f} | "
            f"AUC={m['roc_auc']:.4f} | Train={train_time:.3f}s"
        )

        if m["f1_score"] > best_f1:
            best_f1 = m["f1_score"]
            best_pipe = pipe
            best_name = name

    # Modele non-supervise (Isolation Forest) sur les logs normaux pour detection d'anomalies
    normal_train = X_train[y_train == 0]
    iso_pipe = Pipeline(
        [
            ("prep", clone(preprocessor)),
            ("svd", TruncatedSVD(n_components=50, random_state=42)),
            ("iso", IsolationForest(contamination=0.20, random_state=42, n_jobs=-1)),
        ]
    )
    t0 = time.perf_counter()
    iso_pipe.fit(normal_train)
    iso_train_t = time.perf_counter() - t0
    iso_raw_pred = iso_pipe.predict(X_test)
    iso_pred = np.where(iso_raw_pred == -1, 1, 0)
    iso_m = compute_metrics(y_test, iso_pred)
    iso_m["model"] = "IsolationForest (Unsupervised)"
    iso_m["dataset"] = "ZeroTrust_Text_Logs"
    iso_m["cv_accuracy_mean"] = None
    iso_m["cv_accuracy_std"] = None
    iso_m["train_time_sec"] = round(iso_train_t, 4)
    iso_m["infer_time_sec"] = 0.0
    results.append(iso_m)
    print(
        f"[IsolationForest   ] Acc={iso_m['accuracy']:.4f} | F1={iso_m['f1_score']:.4f} | "
        f"FPR={iso_m['false_positive_rate']:.4f} | Train={iso_train_t:.3f}s"
    )

    joblib.dump(best_pipe, os.path.join(MODELS_DIR, "zero_trust_text_detector.joblib"))
    print(f"--> Meilleur modele logs textuels sauvegarde : {best_name}")
    return results


def train_firewall_models():
    """Entraine et evalue les modeles sur firewall_cleaned.csv."""
    print("\n=== 2. ENTRAINEMENT SUR LES LOGS FIREWALL (firewall.log / UCI) ===")
    df = pd.read_csv(os.path.join(CLEAN_DIR, "firewall_cleaned.csv"))

    num_features = [
        "Source Port",
        "Destination Port",
        "NAT Source Port",
        "NAT Destination Port",
        "Bytes",
        "Bytes Sent",
        "Bytes Received",
        "Packets",
        "Elapsed Time (sec)",
        "pkts_sent",
        "pkts_received",
        "bytes_per_packet",
        "send_receive_ratio",
        "is_well_known_dst_port",
        "is_nat_used",
    ]

    X = df[num_features]
    y = df["incident_label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    models = {
        "LogisticRegression": Pipeline(
            [("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, random_state=42))]
        ),
        "DecisionTree": DecisionTreeClassifier(max_depth=12, random_state=42),
        "RandomForest": RandomForestClassifier(n_estimators=100, max_depth=18, random_state=42, n_jobs=-1),
    }

    results = []
    best_f1 = -1.0
    best_pipe = None
    best_name = None

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for name, pipe in models.items():
        t0 = time.perf_counter()
        pipe.fit(X_train, y_train)
        train_time = time.perf_counter() - t0

        t1 = time.perf_counter()
        y_pred = pipe.predict(X_test)
        infer_time = time.perf_counter() - t1

        y_prob = pipe.predict_proba(X_test)[:, 1]
        cv_acc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy", n_jobs=-1)

        m = compute_metrics(y_test, y_pred, y_prob)
        m["model"] = name
        m["dataset"] = "Firewall_Logs"
        m["cv_accuracy_mean"] = round(float(cv_acc.mean()), 4)
        m["cv_accuracy_std"] = round(float(cv_acc.std()), 4)
        m["train_time_sec"] = round(train_time, 4)
        m["infer_time_sec"] = round(infer_time, 4)
        results.append(m)

        print(
            f"[{name:18s}] Acc={m['accuracy']:.4f} | CV_Acc={m['cv_accuracy_mean']:.4f} | "
            f"F1={m['f1_score']:.4f} | FPR={m['false_positive_rate']:.4f} | "
            f"AUC={m['roc_auc']:.4f} | Train={train_time:.3f}s"
        )

        if m["f1_score"] > best_f1:
            best_f1 = m["f1_score"]
            best_pipe = pipe
            best_name = name

    joblib.dump(best_pipe, os.path.join(MODELS_DIR, "zero_trust_firewall_detector.joblib"))
    print(f"--> Meilleur modele firewall sauvegarde : {best_name}")
    return results


def main():
    text_results = train_text_log_models()
    fw_results = train_firewall_models()
    all_results = text_results + fw_results

    with open(os.path.join(REPORTS_DIR, "phase1_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    summary_rows = []
    for r in all_results:
        summary_rows.append(
            {
                "Dataset": r["dataset"],
                "Model": r["model"],
                "Accuracy": r["accuracy"],
                "CV_Accuracy": r["cv_accuracy_mean"],
                "Precision": r["precision"],
                "Recall": r["recall"],
                "F1_Score": r["f1_score"],
                "FPR": r["false_positive_rate"],
                "ROC_AUC": r["roc_auc"],
                "Train_Time_s": r["train_time_sec"],
                "Infer_Time_s": r["infer_time_sec"],
            }
        )
    pd.DataFrame(summary_rows).to_csv(os.path.join(REPORTS_DIR, "phase1_comparison.csv"), index=False)
    print("\nRapports sauvegardes dans reports/phase1_metrics.json et reports/phase1_comparison.csv")


if __name__ == "__main__":
    main()
