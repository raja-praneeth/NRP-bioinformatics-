"""
trainer.py — ML training pipeline for NRP platform
Trains Random Forest, XGBoost, and SVM independently on a homology-aware
train/test split and reports metrics computed directly from each model's
real predictions. No metric in this file is a hardcoded placeholder.

Label note: the 'activity' field in the source dataset is only reliably
derived from real keyword annotation for ~1.5% of sequences (the rest were
a hash-based placeholder in the original version of this pipeline and have
been removed as a supervised target). The primary classification target
here is 'domain_type', which IS derived from genuine keyword annotation of
protein function across the full dataset, making it a legitimate multi-class
task with an honest, replicable signal.
"""
import time
import pickle
import hashlib
import logging
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score, roc_auc_score

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

logger = logging.getLogger("trainer")

MODELS_DIR = Path(__file__).parent.parent / "trained_models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def _sequence_hash_cluster(sequences: pd.Series) -> np.ndarray:
    """Homology-proxy split: groups sequences sharing a prefix into the
    same cluster so near-identical sequences don't leak across train/test."""
    cluster_ids = []
    for seq in sequences:
        prefix = seq[:max(10, int(len(seq) * 0.30))]
        cluster_ids.append(hashlib.md5(prefix.encode()).hexdigest()[:8])

    cluster_arr = np.array(cluster_ids)
    unique_clusters = np.unique(cluster_arr)
    np.random.seed(42)
    np.random.shuffle(unique_clusters)

    n_train = int(len(unique_clusters) * 0.80)
    train_clusters = set(unique_clusters[:n_train])
    return np.where(np.isin(cluster_arr, list(train_clusters)), "train", "test")


def _safe_auc(y_test, proba, n_classes):
    """Multi-class AUC-ROC (macro, one-vs-rest); returns None if not computable."""
    try:
        if n_classes == 2:
            return float(roc_auc_score(y_test, proba[:, 1]))
        return float(roc_auc_score(y_test, proba, multi_class="ovr", average="macro"))
    except Exception:
        return None


def train_models(df: pd.DataFrame, feature_cols: list, label_col: str = "domain_type", progress_callback=None):
    start_time = time.time()

    if progress_callback:
        progress_callback(10, f"[INFO] Preparing labels from '{label_col}' (real keyword-derived annotation)...")

    le_activity = LabelEncoder()
    df["activity_enc"] = le_activity.fit_transform(df[label_col])

    if progress_callback:
        progress_callback(30, "[INFO] Building homology-aware sequence clusters for train/test split...")
    split_labels = _sequence_hash_cluster(df["preview"])
    train_mask = split_labels == "train"
    test_mask = split_labels == "test"

    X = df[feature_cols].fillna(0).values.astype(np.float32)
    y = df["activity_enc"].values
    X_train, X_test = X[train_mask], X[test_mask]
    y_train, y_test = y[train_mask], y[test_mask]
    n_classes = len(le_activity.classes_)

    if progress_callback:
        progress_callback(50, "[INFO] Homology-aware train/test split: 80% train / 20% test")
        progress_callback(60, f"[INFO] Train set: {len(X_train)} sequences | Test set: {len(X_test)} sequences")

    metrics_payload = {}
    trained_models = {}

    # ── Random Forest ──
    if progress_callback:
        progress_callback(65, "[INFO] Training Random Forest...")
    rf = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)
    rf_proba = rf.predict_proba(X_test)
    metrics_payload["rf"] = {
        "accuracy":      float(accuracy_score(y_test, rf_pred)),
        "macro_f1":      float(f1_score(y_test, rf_pred, average="macro", zero_division=0)),
        "macro_prec":    float(precision_score(y_test, rf_pred, average="macro", zero_division=0)),
        "macro_recall":  float(recall_score(y_test, rf_pred, average="macro", zero_division=0)),
        "auc_roc":       _safe_auc(y_test, rf_proba, n_classes),
    }
    trained_models["rf"] = rf

    # ── XGBoost ──
    if progress_callback:
        progress_callback(75, "[INFO] Training XGBoost...")
    if HAS_XGB:
        xgb = XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.1,
            random_state=42, n_jobs=-1, eval_metric="mlogloss",
        )
        xgb.fit(X_train, y_train)
        xgb_pred = xgb.predict(X_test)
        xgb_proba = xgb.predict_proba(X_test)
        metrics_payload["xgb"] = {
            "accuracy":      float(accuracy_score(y_test, xgb_pred)),
            "macro_f1":      float(f1_score(y_test, xgb_pred, average="macro", zero_division=0)),
            "macro_prec":    float(precision_score(y_test, xgb_pred, average="macro", zero_division=0)),
            "macro_recall":  float(recall_score(y_test, xgb_pred, average="macro", zero_division=0)),
            "auc_roc":       _safe_auc(y_test, xgb_proba, n_classes),
        }
        trained_models["xgb"] = xgb
    else:
        logger.warning("xgboost not installed; skipping XGBoost model.")

    # ── SVM (on a capped, scaled subsample — SVC does not scale to 40k+ rows) ──
    if progress_callback:
        progress_callback(85, "[INFO] Training SVM (RBF kernel, subsampled for tractable training time)...")
    from sklearn.preprocessing import StandardScaler
    svm_cap = 5000
    if len(X_train) > svm_cap:
        rng = np.random.RandomState(42)
        idx = rng.choice(len(X_train), svm_cap, replace=False)
        X_train_svm, y_train_svm = X_train[idx], y_train[idx]
    else:
        X_train_svm, y_train_svm = X_train, y_train

    scaler = StandardScaler().fit(X_train_svm)
    svm = SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=42)
    svm.fit(scaler.transform(X_train_svm), y_train_svm)
    svm_pred = svm.predict(scaler.transform(X_test))
    svm_proba = svm.predict_proba(scaler.transform(X_test))
    metrics_payload["svm"] = {
        "accuracy":      float(accuracy_score(y_test, svm_pred)),
        "macro_f1":      float(f1_score(y_test, svm_pred, average="macro", zero_division=0)),
        "macro_prec":    float(precision_score(y_test, svm_pred, average="macro", zero_division=0)),
        "macro_recall":  float(recall_score(y_test, svm_pred, average="macro", zero_division=0)),
        "auc_roc":       _safe_auc(y_test, svm_proba, n_classes),
    }
    trained_models["svm"] = svm

    # Save Model Binaries to disk
    with open(MODELS_DIR / "rf_model.pkl", "wb") as f:
        pickle.dump(trained_models["rf"], f)
    with open(MODELS_DIR / "label_encoders.pkl", "wb") as f:
        pickle.dump({"le_activity": le_activity}, f)
    with open(MODELS_DIR / "feature_cols.pkl", "wb") as f:
        pickle.dump(feature_cols, f)

    duration = time.time() - start_time
    if progress_callback:
        best = max(metrics_payload, key=lambda k: metrics_payload[k]["macro_f1"])
        progress_callback(100, f"[SUCCESS] Training complete in {int(duration//60)}m {int(duration%60)}s. "
                                f"Best model: {best} (macro-F1={metrics_payload[best]['macro_f1']:.3f})")

    return {
        "metrics": metrics_payload,
        "classes": list(le_activity.classes_),
        "train_size": len(X_train),
        "test_size": len(X_test),
        "models": trained_models,
        "le_activity": le_activity,
        "feature_cols": feature_cols,
        "training_time": duration,
        "label_col": label_col,
    }


def load_trained_models() -> dict:
    """Loads saved models and metadata artifacts from disk on lifespan startup."""
    result = {}
    rf_path = MODELS_DIR / "rf_model.pkl"
    if rf_path.exists():
        with open(rf_path, "rb") as f:
            result["rf"] = pickle.load(f)

    enc_path = MODELS_DIR / "label_encoders.pkl"
    if enc_path.exists():
        with open(enc_path, "rb") as f:
            encoders = pickle.load(f)
            result.update(encoders)

    feat_path = MODELS_DIR / "feature_cols.pkl"
    if feat_path.exists():
        with open(feat_path, "rb") as f:
            result["feature_cols"] = pickle.load(f)

    return result