"""Selection and paired hospital-level summaries. Run directly for a synthetic example."""
from math import isfinite
from statistics import fmean
from decimal import Decimal


def _check(priority, *matrices):
    if not matrices or not matrices[0]:
        raise ValueError("At least one complete row is required")
    n = len(priority)
    if not all(type(x) is bool for x in priority) or not any(priority) or all(priority):
        raise ValueError("Use a fixed Boolean mask with both groups represented")
    for rows in matrices:
        if not rows or any(len(row) != n or
                           any(not isfinite(x) or not 0 <= x <= 1 for x in row)
                           for row in rows):
            raise ValueError("Expected complete AUROC rows on the same hospital axis")


def select_validation(fedprox, bridge, local, priority, margin=0.01):
    """One seed. Rows are consecutive selection-set rounds in chronological order.

    Supply the eligible FedProx trajectory through its stopping point, the BRIDGE
    candidate trajectory, and a fixed per-site local selection AUROC vector.
    Returns one-based indices. Exact ties go to the first round. No test inputs.
    """
    _check(priority, fedprox, bridge, [local])
    if not 0 <= margin <= 1:
        raise ValueError("Invalid non-inferiority margin")
    def total(row):
        return sum(Decimal(str(x)) for x in row)
    f = max(range(len(fedprox)), key=lambda i: total(fedprox[i]))
    cutoff = total(fedprox[f]) - Decimal(str(margin)) * len(priority)
    feasible = [i for i, row in enumerate(bridge) if total(row) >= cutoff]
    def gain(i):
        return sum(Decimal(str(x)) - Decimal(str(y))
                   for x, y, use in zip(bridge[i], local, priority) if use)
    b = max(feasible, key=gain) + 1 if feasible else None
    return {"fedprox": f + 1, "bridge": b}


def summarize(local, comparator, bridge, priority):
    """Rows are matched test evaluations (e.g. seeds), columns are hospitals.

    Each row must be complete and use the same held-out cases for all methods.
    Treat repeated experiments separately when their weighting differs.
    """
    _check(priority, local, comparator, bridge)
    if len({len(local), len(comparator), len(bridge)}) != 1:
        raise ValueError("All arms must have the same rows in the same order")
    def difference(rows, base):
        return [[x-y for x, y in zip(a,b)] for a,b in zip(rows,base)]
    def indicators(rows):
        g = [v for row in difference(rows, local) for v in row]
        return dict(mean_gain=fmean(g), negative_fraction=fmean(v < 0 for v in g),
                    mean_loss=fmean(max(-v, 0) for v in g))
    change = difference(bridge, comparator)
    def group(want):
        return fmean(x for row in change for x,p in zip(row, priority) if p == want)
    p, o = group(True), group(False)
    minima = fmean(min(b)-min(c) for b,c in zip(bridge,comparator))
    return dict(comparator=indicators(comparator), bridge=indicators(bridge),
                priority_change=p, other_change=o, priority_minus_other=p-o,
                difference_of_mean_minima=minima)


if __name__ == "__main__":
    import json
    mask = [True, False, False, False]
    # Illustrative numbers only. The validation and test rows are unrelated.
    print("Synthetic example only")
    print(select_validation([[.7]*4], [[.9,.6,.6,.6], [.75,.71,.7,.7]], [.65]*4, mask))
    print(json.dumps(summarize([[.70]*4], [[.65,.72,.74,.73]],
                               [[.69,.73,.74,.76]], mask), indent=2))
