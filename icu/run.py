"""Run paired Local, FedProx and BRIDGE on prepared mortality partitions."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from partitions import load, selection_key, require
from aggregation import BenefitAwareAggregator, sample_size_weights


def auc(y, p):
    require(np.isfinite(p).all(), "Non-finite prediction")
    n = int(y.sum())
    return float((rankdata(p)[y == 1].sum() - n*(n+1)/2) / (n*(len(y)-n)))


def prepare(site, device):
    # Fit all transformations at training time only, ignoring absent streams.
    train, mask, _ = site["train"]
    stats = []
    for i, x in enumerate(train):
        obs = x[mask[:, i] == 1]
        if len(obs):
            lo, hi = np.percentile(obs, [1, 99], axis=0)
            clipped = np.clip(obs, lo, hi)
            stats.append((lo, hi, clipped.mean(0), clipped.std(0)+1e-6))
        else:
            stats.append(None)
    def tensor(x):
        return torch.as_tensor(x, dtype=torch.float32, device=device)
    result = {}
    for split, (streams, m, y) in site.items():
        features = []
        for i, (x, st) in enumerate(zip(streams, stats)):
            if st is None:
                require(not m[:, i].any(), "Observed stream has no local training measurements")
                features.append(tensor(np.zeros_like(x)))
            else:
                lo, hi, mu, sd = st
                z = (np.clip(x, lo, hi)-mu)/sd
                features.append(tensor(np.where(m[:, i:i+1] == 1, z, 0)))
        result[split] = (features, tensor(m), tensor(y))
    return result


def predict(model, part):
    xs, m, y = part
    model.eval()
    with torch.no_grad():
        p = torch.sigmoid(model(xs, m))
    return y.cpu().numpy(), p.cpu().numpy()


def epoch(net, opt, part, step, budget, shared=None):
    xs, mask, y = part
    net.train()
    frac = step/min(5, budget) if step <= 5 else (1+math.cos(math.pi*(step-5)/(budget-5)))/2
    for g in opt.param_groups:
        g["lr"] = 3e-4 * frac
    for idx in torch.randperm(len(y), device=y.device).split(64):
        m = mask[idx]
        opt.zero_grad(set_to_none=True)
        logits, emb, _ = net([x[idx] for x in xs], m, return_recon=True)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y[idx])
        if net.completion is not None:
            drop = (torch.rand_like(m) < .3) & m.bool()
            drop = drop & (drop.sum(1, keepdim=True) < m.sum(1, keepdim=True))
            if drop.any():
                _, rec = net.completion(emb, m * (~drop))
                loss = loss + .5*(rec[drop]-emb.detach()[drop]).square().mean()
        if shared is not None:
            loss = loss + .005*sum((p-shared[k]).square().sum()
                                    for k, p in net.named_parameters() if k in shared)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5., error_if_nonfinite=True)
        opt.step()


def snapshot(net):
    return {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}


def clients(data, dims, method, device):
    nets = {h: build_model(dims, method).to(device) for h in data}
    opts = {h: torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=1e-4)
            for h, m in nets.items()}
    return nets, opts


def fit_local(data, dims, method, device, epochs):
    nets, opts = clients(data, dims, method, device)
    for h, net in nets.items():
        best, when = -1, 0
        for step in range(1, epochs + 1):
            epoch(net, opts[h], data[h]["train"], step, epochs)
            v = auc(*predict(net, data[h]["sel_val"]))
            if v > best:
                best, state, when = v, snapshot(net), step
            if step-when >= 10:
                break
        net.load_state_dict(state)
    return nets


def signal(net, part, ref, rng):
    y, p = predict(net, part)
    delta = auc(y, p) - auc(y, ref)
    boots = []
    for _ in range(200):
        idx = rng.integers(len(y), size=len(y))
        if 0 < y[idx].sum() < len(y):
            boots.append(auc(y[idx], p[idx])-auc(y[idx], ref[idx]))
    n = int(y.sum())
    return delta, float(np.std(boots)) if boots else .05, len(y), n, len(y)-n


def reset(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


def federate(data, meta, dims, method, seed, args):
    reset(seed)
    rng = np.random.default_rng(seed)
    bridge = method == "bridge"
    if bridge:
        anchors = fit_local(data, dims, "bridge", args.device, args.local_epochs)
        refs = {h: predict(n, data[h]["agg_val"])[1] for h, n in anchors.items()}
        del anchors
        policy = BenefitAwareAggregator({h: pair[0] for h, pair in meta.items()})
    nets, opts = clients(data, dims, method, args.device)
    shared = next(iter(nets.values())).shared_state()
    weights = sample_size_weights({h: len(parts["train"][2]) for h, parts in data.items()})
    best_key, val = None, {}
    for step in range(1, args.rounds+1):
        states, signals = {}, {}
        for h, net in nets.items():
            net.load_shared(shared)
            epoch(net, opts[h], data[h]["train"], step, args.rounds, shared)
            states[h] = net.shared_state()
            if bridge:
                signals[h] = signal(net, data[h]["agg_val"], refs[h], rng)
        if bridge:
            weights = policy.step(step, signals)
        shared = {k: sum(weights[h]*states[h][k] for h in nets) for k in shared}
        for net in nets.values():
            net.load_shared(shared)
        val[step] = {h: auc(*predict(n, data[h]["sel_val"])) for h, n in nets.items()}
        key = selection_key(val[step], meta)
        if best_key is None or key > best_key:
            best_key, when = key, step
            # Snapshot after aggregation, including the corresponding private adapters.
            chosen = {h: snapshot(n) for h, n in nets.items()}
    final = {h: snapshot(n) for h, n in nets.items()}
    return nets, val, {when: chosen, args.rounds: final}, when


def metrics(meta, local, fedprox, bridge):
    def mean(values):
        return float(np.mean(list(values)))

    result = {}
    for name, scores in (("local", local), ("fedprox", fedprox), ("bridge", bridge)):
        gain = np.array([scores[h] - local[h] for h in meta])
        result[name + "_auroc"] = mean(scores.values())
        result[name + "_minimum_auroc"] = min(scores.values())
        if name != "local":
            result[name + "_negative_fraction"] = mean(gain < 0)
            result[name + "_mean_shortfall"] = mean(np.maximum(-gain, 0))
    delta = {h: bridge[h] - fedprox[h] for h in meta}
    priority = mean(delta[h] for h in meta if meta[h][1] == 1)
    other = mean(delta[h] for h in meta if meta[h][1] != 1)
    result.update(priority_change=priority, other_change=other, contrast=priority - other)
    return result


def run(args):
    global torch, build_model
    meta, raw, dims = load(args.root, args.expected_sites, args.expected_stays)
    if args.validate_only:
        print("Input schema and partition checks passed.")
        return
    import torch
    from models import build_model
    require(args.seeds and len(set(args.seeds)) == len(args.seeds) and
            all(0 <= n < 2**32 for n in args.seeds) and args.rounds > 0 and args.local_epochs > 0,
            "Use distinct unsigned 32-bit seeds and positive training budgets")
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    data = {h: prepare(raw[h], args.device) for h in sorted(raw)}
    rules = {"common": [], "fixed": []}
    for seed in args.seeds:
        reset(seed)
        local = fit_local(data, dims, "local", args.device, args.local_epochs)
        arms = [federate(data, meta, dims, method, seed, args)
                for method in ("fedprox", "bridge")]
        # Lock both checkpoint choices before scoring either arm on the test partition.
        baseline = {h: auc(*predict(net, data[h]["test"])) for h, net in local.items()}
        for rule in rules:
            test = []
            for nets, _, kept, choice in arms:
                checkpoint = kept[choice if rule == "common" else args.rounds]
                scores = {}
                for h, net in nets.items():
                    net.load_state_dict(checkpoint[h])
                    scores[h] = auc(*predict(net, data[h]["test"]))
                test.append(scores)
            rules[rule].append(metrics(meta, baseline, *test))
        del arms, local
    summary = {rule: {k: float(np.mean([m[k] for m in rows])) for k in rows[0]}
               for rule, rows in rules.items()}
    output = dict(seeds=args.seeds, rounds=args.rounds, local_epochs=args.local_epochs,
                  metrics=summary, torch_version=str(torch.__version__),
                  numpy_version=np.__version__, device=args.device)
    (args.out/"summary.json").write_text(json.dumps(output, indent=2, allow_nan=False))
    print("Saved summary.json. Review disclosure risk before sharing any output.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--rounds", type=int, default=100)
    ap.add_argument("--local-epochs", type=int, default=100)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path, required=False)
    ap.add_argument("--expected-sites", type=int)
    ap.add_argument("--expected-stays", type=int)
    ap.add_argument("--validate-only", action="store_true")
    args = ap.parse_args()
    if not args.validate_only and args.out is None:
        ap.error("Use --out with a new local directory outside the source tree")
    run(args)
