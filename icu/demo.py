"""Generate four artificial clients and exercise the CLI with temporary input files."""
import argparse
import csv
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from partitions import NAMES, SPLITS


def fixture(root):
    rng = np.random.default_rng(42)
    with (root / "manifest.csv").open("w", newline="") as f:
        manifest = csv.writer(f)
        manifest.writerow(["hospital", "score", "quartile"])
        for i in range(4):
            alias = f"toy{i}"
            folder = root / alias
            folder.mkdir()
            manifest.writerow([alias, .1 + .25 * i, i + 1])
            for split, count in zip(SPLITS, (48, 8, 8, 16)):
                labels = rng.permutation(np.arange(count) % 2)
                mask = rng.random((count, len(NAMES))) > .25
                mask[:, 0] = True
                streams = {"stream__" + key: rng.normal(size=(count, 3)) + labels[:, None] * .2
                           for key in NAMES}
                tokens = np.array([f"{alias}:{split}:{k}" for k in range(count)])
                np.savez(folder / (split + ".npz"), patient_id=tokens, labels=labels,
                         mask=mask, **streams)


if __name__ == "__main__":
    import os
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--validate-only", action="store_true")
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        fixture(root)
        output = root / "results"
        cmd = [sys.executable, str(Path(__file__).with_name("run.py")), str(root),
               "--expected-sites", "4", "--expected-stays", "320", "--rounds", "2",
               "--local-epochs", "2", "--out", str(output)]
        if args.validate_only:
            cmd.append("--validate-only")
        subprocess.run(cmd, check=True, env=dict(os.environ, OMP_NUM_THREADS="1"))
        if not args.validate_only:
            print("Synthetic demonstration only.")
            print((output / "summary.json").read_text())
