"""Local training and checkpoint selection support. No sample-level output leaves the client."""
import hashlib
import os
from pathlib import Path
import tempfile

import numpy as np

from .aggregation import paired_signal
from .data import SiteData
from .metrics import auc, metrics, paired_interval
from .model import AdamW, copy_weights, initialize, predict, train_epoch


GLOBAL_ADAPTER = {"fedavg", "fedprox"}
FEDERATED = GLOBAL_ADAPTER | {"bridge", "bridge_size", "bridge_abs"}


def _integer(config, name, default, lower=1):
    value = config.get(name, default)
    if isinstance(value, bool) or int(value) != value or value < lower:
        raise ValueError(f"{name} must be an integer >= {lower}")
    return int(value)


def _number(config, name, default, lower=0.0):
    value = float(config.get(name, default))
    if not np.isfinite(value) or value < lower:
        raise ValueError(f"{name} must be finite and >= {lower}")
    return value


class SiteClient:
    """One hospital's shared weights, private adapter and matched local baseline.

    'workdir' points to this site's private checkpoint directory. Use a new
    directory per cohort, configuration and seed. A selected checkpoint stored
    here contains the complete deployable fusion head (including the adapter).
    """
    def __init__(self, site_id, manifest, config, workdir):
        self.site_id = str(site_id)
        self.config = dict(config)
        self.workdir = Path(workdir)
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.data = SiteData(manifest)
        self.seed = _integer(config, "seed", 17, 0)
        self.site_seed = int.from_bytes(hashlib.sha256(self.site_id.encode()).digest()[:4], "little")
        self.batch = _integer(config, "batch_size", 64)
        self.epochs = _integer(config, "local_epochs", 1)
        self.rounds = _integer(config, "rounds", 100)
        self.anchor_epochs = _integer(config, "anchor_epochs", self.epochs * self.rounds)
        self.patience = _integer(config, "patience", 10)
        self.bootstrap = _integer(config, "bootstrap_samples", 200, 2)
        self.test_boot = _integer(config, "test_bootstrap", config.get("test_bootstrap_samples", self.bootstrap), 2)
        self.lr = _number(config, "learning_rate", 3e-4, np.finfo(float).tiny)
        self.decay = _number(config, "weight_decay", 1e-4)
        self.clip = _number(config, "grad_clip", 5.0, np.finfo(float).tiny)
        self.mu = _number(config, "prox_mu", 0.01)
        self.warmup = _integer(config, "warmup_rounds", 0, 0)
        if self.warmup > self.rounds:
            raise ValueError("warmup_rounds must not exceed rounds")
        self.schedule = config.get("lr_schedule", "constant")
        if self.schedule not in {"constant", "cosine"}:
            raise ValueError("lr_schedule must be constant or cosine")
        self.base, self.adapter = initialize(*self.data.dimensions,
            _integer(config, "hidden_dim", 64), _integer(config, "adapter_dim", 16), self.seed,
            config.get("fusion", "concat"))
        self.anchor = None
        self.anchor_epoch = None
        self.anchor_predictions = {}
        self.method = None
        self.private = None

    def _seed(self, tag, index=0):
        return np.random.SeedSequence([self.seed, self.site_seed, tag, index])

    def _optimizer(self, round_index):
        idx = min(round_index, self.rounds)
        factor = 1.0
        if self.warmup and idx <= self.warmup:
            factor = idx / self.warmup
        elif self.schedule == "cosine" and self.rounds > self.warmup:
            phase = (idx - self.warmup - 1) / (self.rounds - self.warmup)
            factor = (1.0 + np.cos(np.pi * phase)) / 2.0
        return AdamW(self.lr * factor, self.decay, self.clip)

    def initial_shared(self, method="bridge"):
        if method not in FEDERATED:
            raise ValueError(f"Unknown FL method {method!r}")
        weights = {**self.base, **self.adapter} if method in GLOBAL_ADAPTER else self.base
        return copy_weights(weights)

    def _parts(self, shared):
        """Validate a server state before applying it, making new local copies."""
        expected = {**self.base, **self.adapter} if self.method in GLOBAL_ADAPTER else self.base
        if set(shared) != set(expected):
            raise ValueError("Unexpected shared parameter names for this method")
        fixed = {}
        for key, template in expected.items():
            value = np.asarray(shared[key], dtype=np.float32)
            if value.shape != template.shape or not np.isfinite(value).all():
                raise ValueError(f"Invalid parameter shape or value for {key}")
            fixed[key] = value.copy()
        backbone = {key: fixed[key] for key in self.base}
        private = ({key: fixed[key] for key in self.adapter}
                   if self.method in GLOBAL_ADAPTER else copy_weights(self.private))
        return backbone, private

    def _pred(self, split, model):
        image, text, _ = self.data.load(split)
        return predict(image, text, *model)

    def _persist(self, method, model):
        target = self.workdir / (method + ".npz")
        with tempfile.NamedTemporaryFile(dir=self.workdir, delete=False) as file:
            temporary = Path(file.name)
        try:
            with temporary.open("wb") as stream:
                np.savez_compressed(stream, **model[0], **model[1])
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)

    def load_checkpoint(self, method):
        """Load a previously selected complete site head as (shared, adapter)."""
        if method not in FEDERATED | {"local"}:
            raise ValueError("Unknown saved method")
        with np.load(self.workdir / (method + ".npz"), allow_pickle=False) as params:
            if set(params.files) != set(self.base) | set(self.adapter):
                raise ValueError("Checkpoint does not contain the complete fusion head")
            maps = []
            for templates in (self.base, self.adapter):
                block = {}
                for key, template in templates.items():
                    arr = params[key]
                    if arr.shape != template.shape or not np.isfinite(arr).all():
                        raise ValueError("Incompatible site checkpoint")
                    block[key] = arr
                maps.append(block)
        return tuple(maps)

    def prepare(self):
        """Train a matched local-only reference, selected only on select_val."""
        train = self.data.load("train")
        select = self.data.load("select_val")
        train_pos = int(train[2].sum())
        train_neg = int(len(train[2]) - train_pos)
        if self.anchor is None:
            shared, private = copy_weights(self.base), copy_weights(self.adapter)
            best, stalls = -np.inf, 0
            for epoch in range(1, self.anchor_epochs + 1):
                round_index = 1 + (epoch - 1) // self.epochs
                if (epoch - 1) % self.epochs == 0:
                    opt = self._optimizer(round_index)
                train_epoch(train, shared, private, opt, self.batch, self._seed(1, epoch))
                if epoch % self.epochs and epoch != self.anchor_epochs:
                    continue
                s = predict(select[0], select[1], shared, private)
                score = auc(select[2], s)
                # Single-class select splits cannot support AUROC ranking.
                if score is None:
                    score = -float(np.mean((s - select[2]) ** 2))
                if score > best:
                    best = score
                    self.anchor = copy_weights(shared), copy_weights(private)
                    self.anchor_epoch = epoch
                    stalls = 0
                else:
                    stalls += 1
                    if stalls >= self.patience:
                        break
            self._persist("local", self.anchor)
            for split in ("select_val", "agg_val"):
                self.anchor_predictions[split] = self._pred(split, self.anchor)
        return {"site_id": self.site_id, "n_pos": train_pos, "n_neg": train_neg,
                "train_pos": train_pos, "train_neg": train_neg, "train_n": train_pos + train_neg,
                "image_dim": self.data.dimensions[0], "text_dim": self.data.dimensions[1],
                "train_has_both_classes": bool(train_pos and train_neg), "anchor_epoch": self.anchor_epoch,
                "anchor_select_metric": "auroc" if np.unique(select[2]).size == 2 else "negative_brier",
                "select_local_auc": auc(select[2], self.anchor_predictions["select_val"])}

    def start_method(self, method):
        if self.anchor is None:
            raise RuntimeError("Call prepare before federated training")
        if method not in FEDERATED:
            raise ValueError("Unrecognized federated training method")
        self.method = method
        self.private = copy_weights(self.adapter)
        self.last_round = 0

    def train(self, shared, round_index, method):
        if self.method != method or round_index != self.last_round + 1:
            raise ValueError("Wrong method or out-of-order local training round")
        current, private = self._parts(shared)
        if method in {"bridge", "bridge_abs"}:
            models = current, private
            s = self._pred("agg_val", models)
            signal = paired_signal(self.data.load("agg_val")[2], s,
                                   self.anchor_predictions["agg_val"], n_bootstrap=self.bootstrap,
                                   seed=int(self._seed(2, round_index).generate_state(1)[0]))
        else:
            signal = {}
        ref = {**copy_weights(current), **copy_weights(private)} if method == "fedprox" else None
        opt = self._optimizer(round_index)
        for epoch in range(1 + (round_index - 1) * self.epochs, 1 + round_index * self.epochs):
            train_epoch(self.data.load("train"), current, private, opt, self.batch,
                        self._seed(1, epoch), reference=ref, mu=self.mu if ref is not None else 0)
        self.private = private
        self.last_round = round_index
        returned = {**current, **private} if method in GLOBAL_ADAPTER else current
        return returned, signal

    def validate(self, shared):
        p = self._pred("select_val", self._parts(shared))
        y = self.data.load("select_val")[2]
        result = metrics(y, p)
        ref = auc(y, self.anchor_predictions["select_val"])
        result.update(local_auc=ref, gain=None if ref is None else result["auc"] - ref)
        return result

    def save_best(self, shared):
        self._persist(self.method, self._parts(shared))

    def evaluate(self, method):
        """Evaluate locked selected models on the same held-out pairs."""
        model = self.load_checkpoint(method)
        y = self.data.load("test")[2]
        p = self._pred("test", model)
        result = metrics(y, p)
        base = self._pred("test", self.load_checkpoint("local"))
        local = metrics(y, base)
        seed = int(self._seed(3).generate_state(1)[0])
        result.update(site_id=self.site_id, method=method, local_auc=local["auc"],
                      local_auprc=local["auprc"], local_brier=local["brier"],
                      gain=None if result["auc"] is None else result["auc"] - local["auc"],
                      gain_ci95=paired_interval(y, p, base, self.test_boot, seed))
        if (self.workdir / "fedprox.npz").is_file():
            prox = self._pred("test", self.load_checkpoint("fedprox"))
            prox_auc = auc(y, prox)
            result.update(fedprox_auc=prox_auc,
                          gain_vs_fedprox=None if prox_auc is None else result["auc"] - prox_auc,
                          gain_vs_fedprox_ci95=paired_interval(y, p, prox, self.test_boot, seed))
        return result
