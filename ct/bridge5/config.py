"""One study configuration shared by the coordinator and all five hospitals."""
import hashlib
import json
import math
import re
from pathlib import Path

from .aggregation import BridgeConfig

DEFAULTS = {
    "warmup_rounds": None, "lr_schedule": "cosine",
    "study_id": "ct-report-matching",
    "outcome_id": "matched-pair",
    "feature_set_id": "shared-frozen-image-text-v1",
    "sites": ["site_a", "site_b", "site_c", "site_d", "site_e"],
    "methods": ["fedprox", "bridge"],
    "seed": 2026, "rounds": 100, "local_epochs": 1, "anchor_epochs": None,
    "hidden_dim": 128, "adapter_dim": 32, "batch_size": 64,
    "learning_rate": 0.0003, "weight_decay": 0.0001, "grad_clip": 5.0,
    "patience": 10, "prox_mu": 0.01, "bootstrap_samples": 200,
    "test_bootstrap": 2000, "priority_count": 2, "priority_sites": [],
    "noninferiority_margin": 0.01, "aggregation": {},
    "fusion": "concat",
}
METHODS = ("fedprox", "fedavg", "bridge_size", "bridge_abs", "bridge")

def read_config(filename=None, seed=None):
    supplied = json.loads(Path(filename).read_text(encoding="utf-8")) if filename else {}
    if not isinstance(supplied, dict) or set(supplied) - DEFAULTS.keys():
        raise ValueError(f"Unexpected configuration keys or type: {supplied!r}")
    conf = {**DEFAULTS, **supplied}
    if seed is not None:
        conf["seed"] = seed
    if conf["anchor_epochs"] is None:
        conf["anchor_epochs"] = conf["rounds"] * conf["local_epochs"]
    for key in ("study_id", "outcome_id", "feature_set_id"):
        if not isinstance(conf[key], str) or not conf[key].strip():
            raise ValueError(f"{key} must be a nonempty study identifier")
    sites, methods = conf["sites"], conf["methods"]
    if not isinstance(sites, list) or len(sites) != 5 or not all(isinstance(s, str) and re.fullmatch(r"[a-zA-Z0-9_-]{1,48}",s) for s in sites) or len(set(sites)) != 5:
        raise ValueError("Configure five different site IDs using letters, digits, '-' or '_'")
    if not isinstance(methods, list) or not methods or any(m not in METHODS for m in methods) or len(set(methods)) != len(methods) or (any(m.startswith("bridge") for m in methods) and "fedprox" not in methods):
        raise ValueError("Choose distinct supported methods; BRIDGE requires a locked FedProx comparator")
    conf["methods"] = [m for m in METHODS if m in methods]
    for key in ("rounds", "local_epochs", "anchor_epochs", "hidden_dim", "adapter_dim",
                "batch_size", "patience", "priority_count", "bootstrap_samples", "test_bootstrap"):
        if type(conf[key]) is not int or conf[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if type(conf["seed"]) is not int or not 0 <= conf["seed"] < 2**32:
        raise ValueError("seed must be a 32-bit nonnegative integer")
    for key in ("learning_rate", "weight_decay", "prox_mu", "grad_clip", "noninferiority_margin"):
        if not isinstance(conf[key], (int,float)) or not math.isfinite(conf[key]) or conf[key] < 0:
            raise ValueError(f"Invalid {key}")
    if conf["learning_rate"] == 0 or conf["grad_clip"] == 0 or conf["noninferiority_margin"] > 1:
        raise ValueError("Check learning rate, gradient clip and noninferiority margin")
    priority = conf["priority_sites"]
    if conf["priority_count"] > 5 or not isinstance(priority,list) or set(priority)-set(sites) or len(set(priority)) != len(priority):
        raise ValueError("Invalid priority cohort")
    if conf["fusion"] not in ("concat", "concat_product"):
        raise ValueError("fusion must be 'concat' or 'concat_product'")
    if conf["warmup_rounds"] is None:
        conf["warmup_rounds"] = min(5, conf["rounds"])
    if type(conf["warmup_rounds"]) is not int or not 0 <= conf["warmup_rounds"] <= conf["rounds"] or conf["lr_schedule"] not in ("cosine", "constant"):
        raise ValueError("Invalid learning-rate schedule")
    if min(conf["bootstrap_samples"], conf["test_bootstrap"]) < 2:
        raise ValueError("At least two bootstrap replicates required")
    # Expand the operator's actual defaults into the run manifest.
    conf["aggregation"] = dict(vars(BridgeConfig(**conf["aggregation"])))
    if conf["aggregation"]["signal_mode"] != "gain":
        raise ValueError("Use method bridge_abs for the absolute-performance control; bridge uses returned gain")
    return conf

def fingerprint(conf):
    raw = json.dumps(conf, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()
