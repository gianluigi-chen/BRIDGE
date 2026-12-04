"""Binary discrimination and calibration metrics, computed within each hospital."""
import numpy as np
from scipy.stats import rankdata


def auc(labels, scores):
    y, s = np.asarray(labels), np.asarray(scores)
    n_pos = int(np.sum(y))
    n_neg = y.size - n_pos
    if not n_pos or not n_neg:
        return None
    ranks = rankdata(s, method="average")
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def _average_precision(labels, scores):
    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    positives = np.cumsum(labels[order])
    # Include all tied predictions at the same threshold.
    ends = np.r_[np.flatnonzero(np.diff(sorted_scores)), labels.size - 1]
    tp = positives[ends]
    return float((np.diff(np.r_[0, tp]) * tp / (ends + 1)).sum() / positives[-1])


def metrics(labels, probabilities):
    y = np.asarray(labels)
    p = np.asarray(probabilities, dtype=np.float64)
    if (y.ndim != 1 or not y.size or p.shape != y.shape
            or not np.isin(y, [0, 1]).all() or not np.isfinite(p).all()
            or np.any(p < 0) or np.any(p > 1)):
        raise ValueError("Expected matching binary outcomes and finite probabilities")
    n_pos = int(y.sum())
    n_neg = int(y.size - n_pos)
    return {"n_pos": n_pos, "n_neg": n_neg, "n": int(y.size),
            "auc": auc(y, p),
            "auprc": _average_precision(y, p) if n_pos and n_neg else None,
            "brier": float(np.mean((p - y) ** 2))}


def paired_interval(labels, candidate, reference, samples, seed):
    """95% percentile CI for a paired AUROC difference; stratify by outcome."""
    pos = np.flatnonzero(labels == 1)
    neg = np.flatnonzero(labels == 0)
    if min(len(pos), len(neg)) < 2 or samples < 2:
        return None
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(samples):
        idx = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        diffs.append(auc(labels[idx], candidate[idx]) - auc(labels[idx], reference[idx]))
    return np.quantile(diffs, [0.025, 0.975]).tolist()
