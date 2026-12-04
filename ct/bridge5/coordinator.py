"""Local simulation of the five-client federation protocol."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import csv
import json
import math
import os

import numpy as np
from .aggregation import BridgeConfig, bridge_weights, resource_scores
from .config import fingerprint
from .client import SiteClient


def fresh_directory(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    if any(path.iterdir()):
        raise ValueError(f"Choose an empty output directory: {path}")
    return path


def write_json(path, obj):
    tmp = path.with_name(path.name+".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    os.replace(tmp, path)


class Worker:
    """Only allow the local/test phase transition once all methods were visited."""
    def __init__(self, site, manifest, conf, directory):
        self.site, self.conf, self.manifest = site, conf, manifest
        self.directory = fresh_directory(directory)
        self.client = None
        self.active = None
        self.visited, self.saved = [], set()
        self.sealed = False
        self.round_no = 0
        self.evaluated = set()

    def __call__(self, command, meta, tensors):
        if command == "prepare":
            if self.client is not None or meta.get("fingerprint") != fingerprint(self.conf):
                raise ValueError("Duplicate prepare or study configuration mismatch")
            self.client = SiteClient(self.site, self.manifest, self.conf, self.directory)
            summary = self.client.prepare()
            provenance = Path(self.manifest).parent/"encoding.json"
            summary["encoding_fingerprint"] = None
            if provenance.exists():
                settings = json.loads(provenance.read_text(encoding="utf-8"))
                settings.pop("row_count", None)
                summary["encoding_fingerprint"] = fingerprint(settings)
            return summary, {}
        if self.client is None:
            raise ValueError("prepare first")
        method = meta.get("method")
        if command == "seal":
            if self.visited != self.conf["methods"] or self.sealed:
                raise ValueError("Cannot close model selection before all arms")
            self.sealed = True
            return {}, {}
        if command == "evaluate":
            if not self.sealed or method not in self.saved | {"local"} or method in self.evaluated:
                raise ValueError("Test access requires a locked, unevaluated checkpoint")
            result = self.client.evaluate(method)
            self.evaluated.add(method)
            return result, {}
        if self.sealed:
            raise ValueError("Training has been sealed")
        if command == "start":
            if len(self.visited) >= len(self.conf["methods"]) or method != self.conf["methods"][len(self.visited)]:
                raise ValueError("Unexpected method or order")
            self.client.start_method(method)
            self.active, self.round_no = method, 0
            self.visited.append(method)
            return {}, {}
        if method != self.active or not self.active:
            raise ValueError("Inactive method")
        if command == "initial":
            return {}, self.client.initial_shared(method)
        if command == "train":
            if meta["round"] != self.round_no + 1:
                raise ValueError("Duplicated or out-of-order training round")
            self.round_no += 1
            state, signal = self.client.train(tensors, self.round_no, method)
            return signal, state
        if command == "validate":
            return self.client.validate(tensors), {}
        if command == "save":
            self.client.save_best(tensors)
            self.saved.add(method)
            return {}, {}
        raise ValueError("Invalid protocol operation")


def average(updates, weights, reference):
    if set(updates) != set(weights) or not math.isclose(sum(weights.values()), 1.0, abs_tol=1e-8):
        raise ValueError("Aggregation weights or participant IDs do not match")
    totals = {name: np.zeros(value.shape,dtype=np.float64) for name,value in reference.items()}
    for site, state in updates.items():
        if state.keys() != reference.keys() or not math.isfinite(weights[site]) or weights[site] < 0:
            raise ValueError("Inconsistent shared parameters or invalid weight")
        for name, value in state.items():
            if value.shape != reference[name].shape or value.dtype.kind != "f" or not np.isfinite(value).all():
                raise ValueError("Invalid local shared parameter tensor")
            totals[name] += weights[site]*value
    return {name: value.astype(reference[name].dtype) for name,value in totals.items()}


def metric_mean(rows, sites, key):
    values = [rows[s].get(key) for s in sites]
    if not values or any(v is None for v in values):
        return None
    return float(np.mean(values))


def run(peers, conf, directory):
    """Caller supplies a new run directory and five peers; no patient records arrive here."""
    sites = conf["sites"]
    if set(peers) != set(sites):
        raise ValueError("Exactly the configured five hospitals must participate")
    directory = Path(directory)
    write_json(directory/"config.json", conf)
    write_json(directory/"status.json", {"status":"training"})
    with ThreadPoolExecutor(max_workers=len(sites)) as pool, (directory/"rounds.jsonl").open("x",encoding="utf-8") as log:
        def broadcast(cmd, meta=None, tensors=None):
            def invoke(site):
                return peers[site].call(cmd, meta or {}, tensors or {})
            return dict(zip(sites, pool.map(invoke, sites)))
        def summaries(cmd, meta=None, tensors=None):
            return {s:m for s,(m,_) in broadcast(cmd,meta,tensors).items()}
        try:
            prep = summaries("prepare", {"fingerprint":fingerprint(conf)})
            dims = {(r["image_dim"],r["text_dim"]) for r in prep.values()}
            if len(dims) != 1:
                raise ValueError("Embedding dimensions differ across hospitals")
            encoder_hashes = {r["encoding_fingerprint"] for r in prep.values()} - {None}
            if len(encoder_hashes) > 1:
                raise ValueError("Feature provenance differs. Use matched local extraction settings and weights")
            counts = {s:(prep[s]["n_pos"],prep[s]["n_neg"]) for s in sites}
            resources = resource_scores(counts)
            priority = conf["priority_sites"] or sorted(sites,key=lambda s:(resources[s],s))[:conf["priority_count"]]
            selectable = [s for s in sites if prep[s]["select_local_auc"] is not None]
            select_priority = [s for s in priority if s in selectable]
            if not selectable:
                raise ValueError("No site has both classes on select_val; AUROC selection unavailable")
            samples = {s:sum(counts[s]) for s in sites}
            total = sum(samples.values())
            size_weights = {s:n/total for s,n in samples.items()}
            summary = {
                "sites":sites, "priority_sites":priority, "resources":resources,
                "encoding_provenance_available":{s:prep[s]["encoding_fingerprint"] is not None for s in sites},
                "training_site_summaries":prep, "eligible_select_sites":selectable,
                "eligible_priority_select_sites":select_priority,
                "study_id":conf["study_id"], "outcome_id":conf["outcome_id"],
                "feature_set_id":conf["feature_set_id"], "seed":conf["seed"], "methods":{}
            }
            arms = summary["methods"]
            summary["methods"]["local"] = {"status":"selected","selection":"per-site select_val","sites":{}}
            for method in conf["methods"]:
                meta = {"method":method}
                broadcast("start",meta)
                _, shared = peers[sites[0]].call("initial",meta,{})
                incumbent_score, chosen, debt, stale = None, None, None, 0
                for t in range(1,conf["rounds"]+1):
                    payload = broadcast("train", {**meta,"round":t},shared)
                    signals = {s:payload[s][0] for s in sites}
                    updates = {s:payload[s][1] for s in sites}
                    diagnostics = {}
                    if method in ("bridge", "bridge_abs"):
                        operator = dict(conf["aggregation"])
                        if method == "bridge_abs":
                            operator["signal_mode"] = "absolute"
                        weights,debt,diagnostics = bridge_weights(signals,resources,debt,BridgeConfig(**operator))
                    else:
                        weights = size_weights
                    shared = average(updates,weights,shared)
                    scores = summaries("validate",meta,shared)
                    mean_auc = metric_mean(scores,selectable,"auc")
                    if mean_auc is None:
                        raise ValueError("Model validation AUROCs must match the locked evaluable site set")
                    priority_gain = metric_mean(scores,select_priority,"gain")
                    threshold = (arms["fedprox"]["validation_mean_auc"]-conf["noninferiority_margin"]
                                 if method.startswith("bridge") else None)
                    # Missing a priority site's validation outcomes prevents a complete priority comparator.
                    feasible = threshold is None or (mean_auc >= threshold and len(select_priority)==len(priority))
                    objective = ((priority_gain, mean_auc) if method.startswith("bridge") and feasible
                                 else (mean_auc,))
                    improved = bool(feasible and (incumbent_score is None or objective > incumbent_score))
                    if improved:
                        broadcast("save",meta,shared)
                        incumbent_score, stale = objective, 0
                        chosen = {"status":"selected","round":t,"validation_mean_auc":mean_auc,
                                  "validation_priority_gain":priority_gain,"validation_threshold":threshold}
                        f = directory/(method+"_shared.npz")
                        tmp = f.with_suffix(".tmp.npz")
                        np.savez(tmp, **shared)
                        os.replace(tmp,f)
                    else:
                        stale += 1
                    row = {"method":method,"round":t,"weights":weights,"aggregation_signals":signals,
                           "weight_details":diagnostics,"selection_site_metrics":scores,
                           "validation_mean_auc":mean_auc,"validation_priority_gain":priority_gain,
                           "guard_threshold":threshold,"eligible":feasible,"saved":improved}
                    log.write(json.dumps(row,allow_nan=False)+"\n")
                    log.flush()
                    # With no feasible checkpoint keep searching to the configured round limit.
                    if chosen is not None and stale>=conf["patience"]:
                        break
                arms[method]=chosen or {"status":"no_eligible_checkpoint","round":None,
                                       "reason":"priority selection unavailable or mean-AUROC floor not reached"}
                arms[method]["sites"]={}
            # Test is unreachable from any tuner, even between comparator selection and BRIDGE.
            broadcast("seal")
            csv_rows=[]
            for method, arm in arms.items():
                if arm["status"]!="selected":
                    csv_rows.extend({"site":s, "method":method, "status":arm["status"]} for s in sites)
                    continue
                reports=summaries("evaluate",{"method":method})
                for s,report in reports.items():
                    arm["sites"][s]=report
                    csv_rows.append({"site":s,"method":method,"status":arm["status"],**{k:report.get(k) for k in
                        ("n_pos","n_neg","auc","auprc","brier","local_auc","gain","gain_ci95",
                         "fedprox_auc","gain_vs_fedprox","gain_vs_fedprox_ci95")}})
                valid=[s for s in sites if reports[s]["gain"] is not None]
                valid_pr=[s for s in priority if s in valid]
                arm["test_summary"]={"evaluable_sites":valid,"priority_evaluable_sites":valid_pr,
                    "mean_site_auc":metric_mean(reports,valid,"auc"),"worst_site_auc":min(
                        (reports[s]["auc"] for s in valid),default=None),
                    "mean_site_gain":metric_mean(reports,valid,"gain"),
                    "priority_mean_gain_evaluable":metric_mean(reports,valid_pr,"gain"),
                    "negative_gain_count":sum(reports[s]["gain"] < 0 for s in valid),
                    "negative_gain_denominator":len(valid)}
            with (directory/"site_results.csv").open("x",newline="",encoding="utf-8") as out:
                writer=csv.DictWriter(out,fieldnames=csv_rows[0].keys())
                writer.writeheader()
                writer.writerows(csv_rows)
            write_json(directory/"summary.json",summary)
            write_json(directory/"status.json",{"status":"complete","methods":{m:a["status"] for m,a in arms.items()}})
            return summary
        except Exception:
            write_json(directory/"status.json",{"status":"aborted"})
            raise
