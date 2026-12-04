import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from collections import Counter

from bridge5.data import SPLITS
from bridge5.demo import generate


class Pairing(unittest.TestCase):
    def test_rotation_and_partition_isolation(self):
        with TemporaryDirectory() as tmp:
            generate(tmp, 32, 11)
            for path in Path(tmp).glob("*/features.csv"):
                seen = set()
                with path.open() as stream:
                    rows = list(csv.DictReader(stream))
                for split in SPLITS:
                    subset = [r for r in rows if r["split"] == split]
                    self.assertTrue(subset)
                    true = {r["image_embedding"]: r["text_embedding"] for r in subset if r["label"] == "1"}
                    false = {r["image_embedding"]: r["text_embedding"] for r in subset if r["label"] == "0"}
                    self.assertEqual(true.keys(), false.keys())
                    self.assertEqual(Counter(true.values()), Counter(false.values()))
                    self.assertTrue(all(true[key] != false[key] for key in true))
                    paths = set(true) | set(true.values())
                    self.assertFalse(seen & paths)
                    seen.update(paths)
