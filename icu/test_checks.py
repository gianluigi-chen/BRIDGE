"""Nonclinical invariant tests, including tests of invalid partition inputs."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from partitions import NAMES, load_split, mean_minimum, selection_key
from run import auc


class Checks(unittest.TestCase):
    def test_feedback(self):
        from aggregation import BenefitAwareAggregator
        policy = BenefitAwareAggregator({"x": .3, "y": .3})
        weights = policy.step(1, {"x": (-.1,.01,12,6,6), "y": (.1,.01,12,6,6)})
        self.assertAlmostEqual(sum(weights.values()), 1.)
        self.assertGreater(weights["x"], weights["y"])
        with self.assertRaises(ValueError):
            policy.step(2, {"x": (0,.1,5,5,0), "y": (0,.1,5,5,0)})

    def test_quartiles(self):
        from partitions import load
        from demo import fixture
        with TemporaryDirectory() as td:
            fixture(Path(td))
            self.assertEqual(len(load(td, 4, 320)[0]), 4)
            with self.assertRaises(ValueError):
                load(td, 4, 319)

    def test_equal_feedback(self):
        from aggregation import BenefitAwareAggregator
        scores = dict.fromkeys("abcd", .5)
        actual = BenefitAwareAggregator(scores).step(1, dict.fromkeys(scores,(0,.1,8,3,5)))
        self.assertEqual(actual, dict.fromkeys(scores, .25))

    def test_group_change(self):
        from run import metrics
        meta = {h:(.2*h,h) for h in range(1,5)}
        baseline = dict.fromkeys(meta,.5)
        r = metrics(meta,baseline,baseline,{1:.55,2:.45,3:.5,4:.55})
        self.assertAlmostEqual(r['contrast'], .05)
        self.assertAlmostEqual(r['bridge_negative_fraction'], .25)
        self.assertAlmostEqual(r['bridge_mean_shortfall'], .0125)

    def test_partition(self):
        with TemporaryDirectory() as td:
            p = Path(td)/"fixture.npz"
            data = {"stream__"+name: np.ones((2, 1)) for name in NAMES}
            data.update(labels=np.array([0, 1]), patient_id=np.array(["a","b"]),
                        mask=np.ones((2, len(NAMES)), dtype=bool))
            np.savez(p, **data)
            seen = set()
            load_split(p, seen)
            with self.assertRaises(ValueError):
                load_split(p, seen)
            for k, v in [("labels", [1, 1]), ("patient_id", ["a", "a"]),
                         ("mask", np.ones((2, 4))), ("stream__labs", [[1], [np.nan]])]:
                np.savez(p, **{**data, k:v})
                with self.assertRaises(ValueError):
                    load_split(p, set())

    def test_selection(self):
        a = {"h"+str(i): .5 for i in range(4)}
        b = dict(a, h1=.75)
        self.assertGreater(selection_key(b, a), selection_key(a, a))
        with self.assertRaises(ValueError):
            selection_key({"a": .7}, a)

    def test_minimum(self):
        values = {0:{"a": .5, "b": .8}, 1:{"a": .8, "b": .6}}
        self.assertAlmostEqual(mean_minimum(values), .55)

    def test_auc_ties(self):
        self.assertEqual(auc(np.array([1,0]), np.array([.2,.2])), .5)

    def test_torch_weights(self):
        try:
            import torch
        except ModuleNotFoundError:
            self.skipTest("Install PyTorch to test model state")
        from models import build_model
        from run import snapshot
        for m in ("local", "fedprox", "bridge"):
            model = build_model([2]*5, m)
            self.assertEqual(model.adapter is not None, m == "bridge")
            self.assertEqual(model.completion is not None, m == "bridge")
            state = snapshot(model)
            self.assertFalse(any(x.startswith("adapter.") for x in model.shared_state()))
            with torch.no_grad():
                for p in model.parameters():
                    p.add_(1.)
            model.load_state_dict(state, strict=True)
            for k, x in model.state_dict().items():
                self.assertTrue(torch.equal(x.cpu(), state[k]))


if __name__ == "__main__":
    unittest.main()
