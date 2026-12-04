"""Local matching manifests and paired, frozen per-examination feature vectors."""

import csv
from pathlib import Path

import numpy as np


SPLITS = ("train", "agg_val", "select_val", "test")
COLUMNS = ("patient_id", "split", "label", "image_embedding", "text_embedding")


class SiteData:
    """A site-local dataset; held-out feature arrays are read only on demand."""

    def __init__(self, manifest):
        manifest = Path(manifest).resolve()
        self.root = manifest.parent
        self.rows = {split: [] for split in SPLITS}
        self.cache = {}
        self.dimensions = None
        seen = set()
        with manifest.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if not reader.fieldnames or not set(COLUMNS).issubset(reader.fieldnames):
                raise ValueError("Manifest must include " + ", ".join(COLUMNS))
            for number, row in enumerate(reader, 2):
                row_key = (row["patient_id"] or "").strip()
                split = (row["split"] or "").strip()
                label = (row["label"] or "").strip()
                if not row_key or row_key in seen:
                    raise ValueError(f"Missing or duplicate patient_id on manifest row {number}")
                if split not in self.rows or label not in {"0", "1"}:
                    raise ValueError(f"Invalid split or matching label on row {number}")
                paths = []
                for key in ("image_embedding", "text_embedding"):
                    raw = (row[key] or "").strip()
                    if not raw or Path(raw).is_absolute() or Path(raw).suffix.lower() != ".npy":
                        raise ValueError(f"Expected relative .npy path for {key} on row {number}")
                    paths.append(self.root / raw)
                seen.add(row_key)
                self.rows[split].append((int(label), *paths))
        if any(not rows for rows in self.rows.values()):
            raise ValueError("Each site needs at least one pair in each of the four splits")
        self.load("train")

    @staticmethod
    def _features(paths):
        vectors = []
        for path in paths:
            value = np.load(path, allow_pickle=False)
            if value.ndim != 1 or value.size == 0 or value.dtype.kind not in "ifu":
                raise ValueError(f"Expected one numeric feature vector in {path.name}")
            value = value.astype(np.float32, copy=False)
            if not np.isfinite(value).all():
                raise ValueError(f"Non-finite features in {path.name}")
            vectors.append(value)
        if any(x.shape != vectors[0].shape for x in vectors):
            raise ValueError("Embedding dimensions change within one model and split")
        matrix = np.stack(vectors)
        # Per-examination scaling, with no statistics estimated from other rows.
        norm = np.linalg.norm(matrix.astype(np.float64), axis=1, keepdims=True)
        return (matrix * (np.sqrt(matrix.shape[1]) / np.maximum(norm, 1e-12))).astype(np.float32)

    def load(self, split):
        """Return image, text and binary label arrays in manifest order."""
        if split not in SPLITS:
            raise ValueError(f"Unknown pair split {split!r}")
        if split not in self.cache:
            labels, image_paths, text_paths = zip(*self.rows[split])
            image = self._features(image_paths)
            text = self._features(text_paths)
            dims = (image.shape[1], text.shape[1])
            if self.dimensions is not None and dims != self.dimensions:
                raise ValueError("Embedding dimensions must match the training split")
            self.dimensions = dims
            self.cache[split] = image, text, np.asarray(labels, dtype=np.int8)
        return self.cache[split]
