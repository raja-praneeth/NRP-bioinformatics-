"""
predictor.py — Inference engine for NRP platform
Predicts protein domain_type (functional class) from sequence features using
the trained classifier. Returns an honest error if no model is loaded rather
than fabricated demo output. Novelty scoring uses a real Mahalanobis-distance
computation against class centroids from the training data.
"""
import logging
import re
import numpy as np
from scipy.spatial.distance import mahalanobis
from parser import (
    _clean_sequence, _physicochemical, _stachelhaus_code,
    AMINO_ACIDS, KMERS_2, STACHELHAUS_POSITIONS, MODULE_MOTIF
)

logger = logging.getLogger("predictor")


def extract_features_single(seq: str, feature_cols: list) -> np.ndarray:
    """Extract features from a single sequence, matching the training pipeline.

    The training pipeline uses pd.get_dummies on stach_NNN columns to produce
    one-hot columns like 'stach_235_A', 'stach_235_C', etc. We must replicate
    that encoding here for the feature vector to align with the trained model.
    """
    seq = _clean_sequence(seq)
    n = len(seq)
    row = {}

    # Amino acid composition (single-pass)
    aa_counts = {}
    for aa in seq:
        aa_counts[aa] = aa_counts.get(aa, 0) + 1
    row.update({f"aa_{aa}": aa_counts.get(aa, 0) / max(1, n) for aa in AMINO_ACIDS})

    # Physicochemical properties
    row.update(_physicochemical(seq))

    # Module count
    row["module_count"] = len(MODULE_MOTIF.findall(seq))

    # K-mer frequencies (single-pass)
    kmer_counts = {}
    for idx in range(max(0, n - 1)):
        km = seq[idx:idx+2]
        kmer_counts[km] = kmer_counts.get(km, 0) + 1
    denom = max(1, n - 1)
    for km in KMERS_2:
        row[f"k2_{km}"] = kmer_counts.get(km, 0) / denom

    # Stachelhaus one-hot encoding — replicate pd.get_dummies behavior
    stach_raw = _stachelhaus_code(seq)
    for pos in STACHELHAUS_POSITIONS:
        col_prefix = f"stach_{pos}"
        residue = stach_raw.get(col_prefix, "X")
        # For each feature_col that starts with this prefix, set 1 if it
        # matches the residue at this position, 0 otherwise
        for fc in feature_cols:
            if fc.startswith(col_prefix + "_"):
                # The suffix after "stach_NNN_" is the residue letter
                expected_residue = fc[len(col_prefix) + 1:]
                row[fc] = 1.0 if residue == expected_residue else 0.0

    return np.array([row.get(col, 0.0) for col in feature_cols], dtype=np.float32)


class NoveltyScorer:
    def __init__(self):
        self.centroids = {}
        self.cov_inv   = None
        self.fitted    = False

    def fit(self, X: np.ndarray, y: np.ndarray):
        for cls in np.unique(y):
            mask = y == cls
            if mask.sum() > 0:
                self.centroids[cls] = X[mask].mean(axis=0)
        try:
            cov = np.cov(X, rowvar=False) + np.eye(X.shape[1]) * 1e-6
            self.cov_inv = np.linalg.inv(cov)
        except Exception:
            self.cov_inv = np.eye(X.shape[1])
        self.fitted = True

    def score(self, x: np.ndarray, predicted_class: int) -> float:
        if not self.fitted or predicted_class not in self.centroids:
            return 50.0
        try:
            dist = mahalanobis(x, self.centroids[predicted_class], self.cov_inv)
        except Exception:
            dist = float(np.linalg.norm(x - self.centroids[predicted_class]))
        return float(min(100.0, max(0.0, 100 * (1 - np.exp(-dist / 8.0)))))


_novelty_scorer = NoveltyScorer()


def initialize_novelty_scorer(X_train: np.ndarray, y_train: np.ndarray):
    global _novelty_scorer
    _novelty_scorer.fit(X_train, y_train)


def predict_sequence(sequence: str, seq_id: str, models: dict, feature_cols: list, le_activity) -> dict:
    seq = _clean_sequence(sequence)
    if len(seq) < 10:
        return {"error": "Sequence too short (minimum 10 amino acids)"}

    x   = extract_features_single(seq, feature_cols)
    rf  = models.get("rf")
    if rf is None:
        return {"error": "No trained model loaded. Run the training pipeline first."}

    x2d         = x.reshape(1, -1)
    pred_enc    = int(rf.predict(x2d)[0])
    proba       = rf.predict_proba(x2d)[0]
    confidence  = round(float(proba.max()) * 100, 1)

    try:
        domain_label = le_activity.inverse_transform([pred_enc])[0]
    except Exception:
        domain_label = "unknown"

    novelty_score = round(_novelty_scorer.score(x, pred_enc), 1)
    novel_status  = ("Potential Novel NRP Candidate" if novelty_score > 70
                     else "Possibly novel" if novelty_score > 40
                     else "Known / typical for its class")

    stach_code = "".join(
        seq[pos - 1] if (pos - 1) < len(seq) else "X"
        for pos in STACHELHAUS_POSITIONS
    )

    # Build probability dict safely
    try:
        classes = list(le_activity.classes_)
        prob_dict = {}
        for i, c in enumerate(classes):
            if i < len(proba):
                prob_dict[c] = round(float(proba[i]) * 100, 1)
    except Exception:
        prob_dict = {}

    return {
        "seq_id":              seq_id,
        "sequence_length":     len(seq),
        "predicted_domain_type": domain_label,
        "confidence":          confidence,
        "novelty_score":       novelty_score,
        "novel_status":        novel_status,
        "is_novel_candidate":  novelty_score > 70,
        "stachelhaus_code":    stach_code,
        "probabilities":       prob_dict,
    }
