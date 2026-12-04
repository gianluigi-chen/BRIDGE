"""Input validation and checkpoint rules. Contains no clinical data."""
import csv
import re
from decimal import Decimal
from pathlib import Path
import numpy as np

SPLITS = ("train", "agg_val", "sel_val", "test")
NAMES = ("demographics", "vitals", "labs", "meds_interventions", "diagnoses_severity")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def load_split(path, seen):
    with np.load(path, allow_pickle=False) as z:
        required = {"patient_id", "labels", "mask"} | {"stream__"+k for k in NAMES}
        require(len(z.files) == len(required) and set(z.files) == required, "Invalid NPZ schema")
        ids, y, m = z["patient_id"], z["labels"], z["mask"]
        require(ids.ndim == 1 and ids.dtype.kind == "U", "Use Unicode patient tokens")
        n = len(ids)
        require(y.shape == (n,) and y.dtype.kind in "buif" and
                set(np.unique(y)) == {0, 1}, "Expected a binary endpoint with both classes")
        require(m.shape == (n, len(NAMES)) and np.isin(m, [0, 1]).all()
                and m.any(axis=1).all(), "Invalid stream mask")
        tokens = set(ids.tolist())
        require(len(tokens) == n and all(x.strip() == x and x for x in tokens),
                "One nonempty patient token per eligible stay required")
        require(not (tokens & seen), "Repeated patient across partitions or hospitals")
        xs = [z["stream__"+k] for k in NAMES]
        for x in xs:
            require(x.ndim == 2 and x.shape[0] == n and x.shape[1] > 0 and
                    x.dtype.kind in "uif" and np.isfinite(x).all(), "Invalid stream")
        seen.update(tokens)
    return xs, m.astype(np.float32), y.astype(np.float32)


def load(root, expected_sites=None, expected_stays=None):
    root = Path(root)
    with (root/"manifest.csv").open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        require(reader.fieldnames == ["hospital", "score", "quartile"], "Invalid manifest")
        rows = list(reader)
    require(len(rows) >= 4 and len(rows) % 4 == 0, "Require four equally sized quartiles")
    require(expected_sites is None or len(rows) == expected_sites, "Unexpected site count")
    seen, meta, data, dims = set(), {}, {}, None
    for row in rows:
        h, score, q = row["hospital"], float(row["score"]), int(row["quartile"])
        require(None not in row and re.fullmatch(r"[A-Za-z0-9_-]+", h) and h not in meta
                and 0 <= score <= 1, "Invalid site or score")
        meta[h] = (score, q)
        data[h] = {}
        for split in SPLITS:
            xs, m, y = load_split(root/h/(split+".npz"), seen)
            if split != "train":
                available = data[h]["train"][1].any(axis=0)
                require(not m[:, ~available].any(), "Stream has no training observations")
            widths = tuple(x.shape[1] for x in xs)
            if dims is None:
                dims = widths
            require(widths == dims, "Inconsistent stream dimensions")
            data[h][split] = (xs, m, y)
    require(expected_stays is None or len(seen) == expected_stays, "Unexpected stay count")
    require([q for score, q in sorted(meta.values())] == [q for q in range(1, 5) for _ in range(len(rows) // 4)],
            "Quartile assignments disagree with site scores")
    return meta, data, dims


def selection_key(validation, sites):
    require(bool(sites) and set(validation) == set(sites) and all(0 <= x <= 1 for x in validation.values()),
            "Incomplete or invalid set of validation AUROCs")
    return sum(Decimal(str(v)) for v in validation.values())


def mean_minimum(test_by_seed):
    return float(np.mean([min(by_site.values()) for by_site in test_by_seed.values()]))
