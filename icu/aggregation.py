"""BRIDGE feedback controller for binary outcomes."""
import numpy as np


def sample_size_weights(counts):
    total = sum(counts.values())
    if not counts or min(counts.values()) < 1:
        raise ValueError("Every site needs training examples")
    return {site: size / total for site, size in counts.items()}


def standardize(column):
    centered = column - column.mean()
    sd = column.std()
    return centered / sd if sd > 1e-12 else np.zeros_like(column)


class BenefitAwareAggregator:
    """Consume one (gain, bootstrap SD, total, positives, negatives) tuple per site."""

    def __init__(self, scores):
        self.sites = tuple(sorted(scores))
        self.score = np.array([scores[h] for h in self.sites], dtype=float)
        if not self.sites or not ((0 <= self.score) & (self.score <= 1)).all():
            raise ValueError("Expected training scores between zero and one")
        self.memory = np.zeros_like(self.score)
        self.round = 0

    def step(self, round_idx, signals):
        if round_idx != self.round + 1 or set(signals) != set(self.sites):
            raise ValueError("Require sequential rounds and complete site feedback")
        values = np.array([signals[h] for h in self.sites], dtype=float)
        gain, uncertainty, count, pos, neg = values.T
        if (not np.isfinite(values).all() or np.any(uncertainty < 0)
                or np.any(pos <= 0) or np.any(neg <= 0) or np.any(pos + neg != count)
                or np.any(abs(gain) > 1)):
            raise ValueError("Invalid validation signal or class support")
        support = 2 / (1 / pos + 1 / neg)
        reliability = support / (support + 50)
        adjusted = gain.mean() + reliability * (gain - gain.mean())
        target = .02 * (2 - self.score)
        self.memory *= .9
        self.memory += np.maximum(target - adjusted, 0) + 2 * np.maximum(-adjusted, 0)
        logits = (standardize(reliability) + standardize(self.memory)
                  - standardize(self.score) - standardize(uncertainty))
        logits = logits.clip(-3, 3)
        weights = np.exp(logits - logits.max())
        self.round = round_idx
        return dict(zip(self.sites, (weights / weights.sum()).tolist()))
