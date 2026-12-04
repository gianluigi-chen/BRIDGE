"""Generate artificial paired vectors and rotate reports within client and split."""
import csv
from pathlib import Path

import numpy as np

from .data import COLUMNS, SPLITS


def matching_rows(exams):
    """Use an already shuffled sequence of (case key, image file, text file)."""
    if len(exams) < 2 or len({row[0] for row in exams}) != len(exams):
        raise ValueError("Each partition needs at least two distinct synthetic cases")
    for j, (key, image, text) in enumerate(exams):
        yield key + "_pos", "1", image, text
        yield key + "_neg", "0", image, exams[(j + 1) % len(exams)][2]


def generate(root, patients, seed):
    if patients < 24 or seed < 0:
        raise ValueError("Use at least 24 cases per client and a nonnegative seed")
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError("Choose a new or empty demo directory")
    rng = np.random.default_rng(seed)
    image_map, text_map = rng.normal(size=(5, 12)), rng.normal(size=(5, 10))
    for site, suffix in enumerate("abcde"):
        folder = root / ("site_" + suffix)
        folder.mkdir()
        n = patients + site * max(4, patients // 8)
        order = rng.permutation(n)
        groups = np.split(order, [round(a * n) for a in (0.6, 0.7, 0.8)])
        with (folder / "features.csv").open("w", encoding="utf-8", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(COLUMNS)
            for split, cases in zip(SPLITS, groups):
                exams = []
                for idx in cases:
                    key = f"toy_{suffix}_{idx}"
                    latent = rng.normal(size=5)
                    paths = []
                    for name, matrix in [("image", image_map), ("text", text_map)]:
                        value = latent @ matrix + rng.normal(scale=0.4 + site * 0.1, size=matrix.shape[1])
                        path = key + "_" + name + ".npy"
                        np.save(folder / path, value.astype("float32"), allow_pickle=False)
                        paths.append(path)
                    exams.append((key, *paths))
                for key, label, image, text in matching_rows(exams):
                    writer.writerow([key, split, label, image, text])
