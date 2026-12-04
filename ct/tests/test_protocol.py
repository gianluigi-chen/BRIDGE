"""End-to-end isolation of the locked hospital test partitions."""

import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
SITES = tuple(f"site_{suffix}" for suffix in "abcde")


def run_cli(*args):
    env = os.environ.copy()
    # Pin BLAS only to make this small integration check economical.
    env.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    run = subprocess.run(
        [sys.executable, "-m", "bridge5", *map(str, args)],
        cwd=PACKAGE_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    if run.returncode:
        raise AssertionError(f"bridge5 failed ({run.returncode})\n{run.stdout}\n{run.stderr}")


def flip_test_outcomes(manifest):
    with manifest.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        fields, rows = reader.fieldnames, list(reader)
    test_rows = [row for row in rows if row["split"] == "test"]
    if {row["label"] for row in test_rows} != {"0", "1"}:
        raise AssertionError("This fixture requires both classes at each test site")
    for row in test_rows:
        row["label"] = str(1 - int(row["label"]))
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


class TestSealedTestPatients(unittest.TestCase):
    def test_changing_test_outcomes_changes_only_final_evaluation(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            data, config = folder / "data", folder / "config.json"
            run_cli("demo", "--root", data, "--patients", 80)
            config.write_text(json.dumps({
                "rounds": 3,
                "anchor_epochs": 3,
                "local_epochs": 1,
                "patience": 3,
                "hidden_dim": 8,
                "adapter_dim": 4,
                "bootstrap_samples": 20,
                "test_bootstrap": 20,
                "methods": ["fedprox", "bridge"],
                "noninferiority_margin": 1.0,
            }), encoding="utf-8")
            original, flipped = folder / "original", folder / "flipped"

            def simulate(output):
                run_cli("simulate", "--data-root", data, "--out", output, "--config", config)
                return json.loads((output / "summary.json").read_text(encoding="utf-8"))

            before = simulate(original)
            for site in SITES:
                flip_test_outcomes(data / site / "features.csv")
            after = simulate(flipped)
            # Reversing all held-out labels changes test AUROC to 1-old_AUROC,
            # while the full sequence of aggregation and selection stays identical.
            original_history = (original / "rounds.jsonl").read_text(encoding="utf-8")
            self.assertTrue(original_history.strip())
            self.assertEqual(original_history, (flipped / "rounds.jsonl").read_text(encoding="utf-8"))
            for method in ("fedprox", "bridge"):
                first = before["methods"][method]
                second = after["methods"][method]
                self.assertEqual(first["round"], second["round"])
                self.assertEqual(set(first["sites"]), set(SITES))
                for site in SITES:
                    for key in ("auc", "local_auc"):
                        original_auc = first["sites"][site][key]
                        flipped_auc = second["sites"][site][key]
                        self.assertAlmostEqual(original_auc + flipped_auc, 1.0, places=10)


if __name__ == "__main__":
    unittest.main()
