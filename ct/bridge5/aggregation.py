"""BRIDGE weights for one binary task. Only client summaries reach the server.

BRIDGE manuscript, Methods: paired gain over a trained
local reference, support-based shrinkage, higher gain targets at low-resource
sites, decayed deficit and negative-transfer barrier, bootstrap SE, followed
by z(R) + lambda * [z(debt) + z(1-resource) - z(SE)] and softmax. The manuscript
sets temperature and the selected lambda to one. The detailed support,
shrinkage, target, debt, clipping, bootstrap and missing-statistic conventions
implemented here are explicit implementation choices for this CT adaptation.
Weight stability is logged for auditing; no implicit minimum-share constraint
or claim of mean-AUROC noninferiority is imposed by the softmax.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class BridgeConfig:
    lambda_gain: float = 1.0
    temperature: float = 1.0
    reliability_prior: float = 20.0
    state_decay: float = 0.8
    target_base: float = 0.0
    target_slope: float = 0.02
    negative_penalty: float = 1.0
    score_clip: float = 4.0
    signal_mode: str = "gain"

    def __post_init__(self):
        for name in ("lambda_gain", "temperature", "reliability_prior", "state_decay",
                     "target_base", "target_slope", "negative_penalty", "score_clip"):
            if not np.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite")
        if min(self.temperature, self.reliability_prior, self.score_clip) <= 0:
            raise ValueError("temperature, reliability_prior and score_clip must be positive")
        if min(self.lambda_gain, self.target_slope, self.negative_penalty) < 0:
            raise ValueError("lambda_gain, target_slope and negative_penalty must be nonnegative")
        if not 0 <= self.state_decay < 1:
            raise ValueError("state_decay must be in [0, 1)")
        if self.signal_mode not in ("gain", "absolute"):
            raise ValueError("signal_mode must be 'gain' or 'absolute'")


def _count(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError("class counts must be nonnegative integers")
    return int(value)


def _effective_support(n_pos: int, n_neg: int) -> float:
    """Effective count equals total n for balanced classes and zero for one class."""
    n_pos, n_neg = _count(n_pos), _count(n_neg)
    total = n_pos + n_neg
    return 4.0 * n_pos * n_neg / total if total else 0.0


def resource_scores(train_counts: Mapping[str, tuple[int, int]]) -> dict[str, float]:
    """CT adaptation of SDR using TRAINING counts only, ordered (positive, negative).

    Normalize training N and effective class support across the fixed cohort.
    Omit constant components. A fully tied cohort gets 0.5 at every site.
    Complete CT/report pairing is an inclusion criterion and adds no contrast.
    Prefer passing externally prespecified, training-derived scores if available.
    """
    if not train_counts:
        raise ValueError("empty resource cohort")
    names = sorted(train_counts)
    measures = []
    for name in names:
        n_pos, n_neg = (_count(n) for n in train_counts[name])
        measures.append([n_pos + n_neg, _effective_support(n_pos, n_neg)])
    data = np.asarray(measures, dtype=float)
    spans = np.ptp(data, axis=0)
    varying = spans > 0
    if varying.any():
        columns = data[:, varying]
        scores = ((columns - columns.min(axis=0)) / spans[varying]).mean(axis=1)
    else:
        scores = np.full(len(names), 0.5)
    return {name: float(s) for name, s in zip(names, scores)}


def _auc(positive_scores: np.ndarray, negative_scores: np.ndarray) -> float:
    """Mann–Whitney AUC with half credit for ties."""
    negatives = np.sort(negative_scores)
    left = np.searchsorted(negatives, positive_scores, "left")
    right = np.searchsorted(negatives, positive_scores, "right")
    return float((0.5 * left + 0.5 * right).mean() / len(negatives))


def paired_signal(labels: Sequence[int], collaborative_scores: Sequence[float],
                  local_scores: Sequence[float], *, n_bootstrap: int = 200,
                  seed: int = 0) -> dict:
    """Estimate the paired AUROC gain on aligned aggregation-feedback rows.

    Bootstrap positive and negative rows separately, sharing each draw across
    the two predictors. Each synthetic case appears in both classes. This is
    row resampling, with no clustering by examination or patient. Uncertainty
    is undefined when either class contains fewer than two examples.
    """
    if _count(n_bootstrap) < 2:
        raise ValueError("n_bootstrap must be at least 2")
    y = np.asarray(labels)
    c = np.asarray(collaborative_scores, dtype=float)
    l = np.asarray(local_scores, dtype=float)
    if y.ndim != 1 or y.shape != c.shape or y.shape != l.shape:
        raise ValueError("expected three aligned one-dimensional arrays")
    if not np.isin(y, [0, 1]).all() or not np.isfinite(c).all() or not np.isfinite(l).all():
        raise ValueError("labels must be binary and all predictions finite")
    pos, neg = y == 1, y == 0
    n_pos, n_neg = int(pos.sum()), int(neg.sum())
    result = dict(n_pos=n_pos, n_neg=n_neg, auc=None, local_auc=None, gain=None,
                  uncertainty=None, auc_uncertainty=None)
    if not n_pos or not n_neg:
        return result
    cp, cn, lp, ln = c[pos], c[neg], l[pos], l[neg]
    auc, anchor = _auc(cp, cn), _auc(lp, ln)
    result.update(auc=auc, local_auc=anchor, gain=auc-anchor)
    if min(n_pos, n_neg) < 2:
        return result
    rng = np.random.default_rng(seed)
    estimates = np.empty((n_bootstrap, 2))
    for b in range(n_bootstrap):
        i = rng.integers(n_pos, size=n_pos)
        j = rng.integers(n_neg, size=n_neg)
        auc_b = _auc(cp[i], cn[j])
        estimates[b] = auc_b - _auc(lp[i], ln[j]), auc_b
    se = estimates.std(axis=0, ddof=1)
    result.update(uncertainty=float(se[0]), auc_uncertainty=float(se[1]))
    return result


def _z(values: np.ndarray) -> np.ndarray:
    sd = values.std()
    if sd <= 1e-12:
        return np.zeros_like(values)
    return (values - values.mean()) / sd


def bridge_weights(signals: Mapping[str, dict], resources: Mapping[str, float],
                   previous_debt: Mapping[str, float] | None = None,
                   config: BridgeConfig | None = None) -> tuple[dict, dict, dict]:
    """One server update, returning (weights, next_debt, per_site_audit).

    CT specification: R = effective validation count / (count + prior).
    Shrink toward the unweighted mean of estimable signals. The gain target is
    t = target_base + target_slope*(1-resource); update debt with
    max(0, decay*old_debt + t - shrunk + penalty*max(0,-shrunk)). Debt may
    decrease after recovery. If a validation AUC is unobservable, previous
    debt only decays; a conservative uncertainty is used. If no AUC can be
    estimated, all participating sites get uniform weight. Uncertainty enters
    the final score once. No raw participant predictions are accepted here.

    The optional absolute-AUC ablation replaces gain with the collaborative
    AUC minus the cohort mean AUC (to put the target on a difference scale).
    It uses the collaborative AUC SE and does not use local-reference scores.
    """
    cfg = config or BridgeConfig()
    if not signals:
        raise ValueError("no participating sites")
    sites = sorted(signals)
    if not set(sites).issubset(resources):
        raise ValueError("resource score missing for a participating site")
    resources_array = np.array([resources[i] for i in sites], dtype=float)
    if not np.isfinite(resources_array).all() or np.any((resources_array < 0) | (resources_array > 1)):
        raise ValueError("resource scores must be finite and in [0, 1]")
    previous = {} if previous_debt is None else previous_debt
    old = np.array([previous.get(s, 0.0) for s in sites], dtype=float)
    if not np.isfinite(old).all() or (old < 0).any():
        raise ValueError("prior debts must be finite and nonnegative")
    target = cfg.target_base + cfg.target_slope * (1 - resources_array)
    debt = cfg.state_decay * old
    is_gain = cfg.signal_mode == "gain"
    value_key, se_key = ("gain", "uncertainty") if is_gain else ("auc", "auc_uncertainty")
    raw = np.full(len(sites), np.nan)
    reliability = np.zeros(len(sites))
    se = np.full(len(sites), 1.0 if is_gain else 0.5)
    se_missing = np.ones(len(sites), dtype=bool)
    for k, site in enumerate(sites):
        item = signals[site]
        support = _effective_support(item["n_pos"], item["n_neg"])
        reliability[k] = support / (support + cfg.reliability_prior)
        value = item.get(value_key)
        if value is None:
            if support:
                raise ValueError(f"{site}: two-class signal is missing")
            continue
        if not support or not np.isfinite(value) or not (-float(is_gain) <= value <= 1):
            raise ValueError(f"{site}: invalid {value_key} or unsupported classes")
        raw[k] = value
        uncertainty = item.get(se_key)
        if uncertainty is not None:
            if not np.isfinite(uncertainty) or uncertainty < 0:
                raise ValueError(f"{site}: invalid uncertainty")
            se[k] = uncertainty
            se_missing[k] = False
    valid = np.isfinite(raw)
    shrunk = np.full(len(sites), np.nan)
    score = np.zeros(len(sites))
    if valid.any():
        observed_mean = raw[valid].mean()
        values = raw[valid] if is_gain else raw[valid] - observed_mean
        center = observed_mean if is_gain else 0.0
        r = reliability[valid]
        shrunk[valid] = r * values + (1 - r) * center
        estimated = shrunk[valid]
        increment = target[valid] - estimated + cfg.negative_penalty * np.maximum(0, -estimated)
        debt[valid] = np.maximum(0, debt[valid] + increment)
        score = _z(reliability) + cfg.lambda_gain * (_z(debt) + _z(1-resources_array) - _z(se))
        score = np.clip(score, -cfg.score_clip, cfg.score_clip)
    with np.errstate(over="ignore", under="ignore"):
        relative = np.maximum((score - score.max()) / cfg.temperature, -700.0)
        weight = np.exp(relative)
    weight /= weight.sum()
    weights = {site: float(weight[k]) for k, site in enumerate(sites)}
    next_debt = {site: float(debt[k]) for k, site in enumerate(sites)}
    details = {}
    for k, site in enumerate(sites):
        details[site] = dict(weight=weights[site], score=float(score[k]),
                             resource=float(resources_array[k]), reliability=float(reliability[k]),
                             target=float(target[k]), raw_signal=float(raw[k]) if valid[k] else None,
                             shrunk_signal=float(shrunk[k]) if valid[k] else None,
                             debt=next_debt[site], uncertainty_used=float(se[k]),
                             uncertainty_fallback=bool(se_missing[k]),
                             all_signals_unavailable=not bool(valid.any()))
    return weights, next_debt, details
