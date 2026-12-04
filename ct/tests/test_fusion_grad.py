"""Finite-difference check of the hand-written gradients for both fusion modes."""
import unittest

import numpy as np

from bridge5.model import _forward, gradients, initialize


def loss(image, text, labels, shared, private):
    logits = _forward(image, text, shared, private)[0].astype(np.float64)
    p = 1 / (1 + np.exp(-logits))
    return float(np.mean(-labels * np.log(p) - (1 - labels) * np.log(1 - p)))


class FusionGradient(unittest.TestCase):
    def check(self, fusion):
        rng = np.random.default_rng(0)
        shared, private = initialize(6, 5, 4, 3, seed=1, fusion=fusion)
        shared = {k: v.astype(np.float64) for k, v in shared.items()}
        private = {k: rng.normal(scale=0.5, size=v.shape) for k, v in private.items()}  # exercise adapter path
        image, text = rng.normal(size=(7, 6)), rng.normal(size=(7, 5))
        labels = rng.integers(0, 2, size=7).astype(np.float64)
        gs, gp = gradients(image, text, labels, shared, private)
        for params, grads in ((shared, gs), (private, gp)):
            for key, value in params.items():
                numeric = np.zeros_like(value)
                for idx in np.ndindex(value.shape):
                    old = value[idx]
                    value[idx] = old + 1e-6
                    up = loss(image, text, labels, shared, private)
                    value[idx] = old - 1e-6
                    down = loss(image, text, labels, shared, private)
                    value[idx] = old
                    numeric[idx] = (up - down) / 2e-6
                np.testing.assert_allclose(grads[key], numeric, rtol=1e-4, atol=1e-7, err_msg=f"{fusion}:{key}")

    def test_concat(self):
        self.check("concat")

    def test_concat_product(self):
        self.check("concat_product")


if __name__ == "__main__":
    unittest.main()
