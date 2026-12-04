import json
import unittest

import numpy as np

from bridge5.aggregation import BridgeConfig, bridge_weights, paired_signal, resource_scores


class AggregationChecks(unittest.TestCase):
    def test_paired_auc_ties_and_paired_se(self):
        y = [0, 1, 0, 1, 0, 1]
        prediction = [0, 0, 1, 1, 2, 2]
        result = paired_signal(y, prediction, prediction, n_bootstrap=40, seed=12)
        self.assertAlmostEqual(result["auc"], 0.5)
        self.assertEqual(result["gain"], 0)
        self.assertEqual(result["uncertainty"], 0)
        self.assertGreater(result["auc_uncertainty"], 0)
        self.assertEqual(paired_signal(y, prediction, prediction, n_bootstrap=40, seed=12), result)

    def test_exact_scores_debt_and_sign(self):
        low = paired_signal([0, 1]*15, [1, 0]*15, [0, 1]*15, n_bootstrap=10)
        high = paired_signal([0, 1]*15, [0, 1]*15, [1, 0]*15, n_bootstrap=10)
        same_resource = {"A": 0.5, "B": 0.5}
        weights, debt, detail = bridge_weights({"A": low, "B": high}, same_resource)
        self.assertAlmostEqual(detail["A"]["reliability"], 0.6)
        self.assertAlmostEqual(detail["A"]["shrunk_signal"], -0.6)
        self.assertAlmostEqual(debt["A"], 1.21)
        self.assertEqual(debt["B"], 0)
        self.assertAlmostEqual(weights["A"], 1.0/(1.0+np.exp(-2)))
        recovered = bridge_weights({"A": high, "B": high}, same_resource, debt)[1]
        self.assertLess(recovered["A"], debt["A"])

    def test_ablation_and_zero_variance(self):
        y = [0, 1]*4
        a = paired_signal(y, y, y, n_bootstrap=8)
        b = paired_signal(y, y, 1-np.array(y), n_bootstrap=8)
        weights, _, _ = bridge_weights({"A": a, "B": b}, {"A": .5, "B": .5},
                                        config=BridgeConfig(signal_mode="absolute"))
        self.assertEqual(weights, {"A": .5, "B": .5})

    def test_one_class_and_degenerate_validation(self):
        one = paired_signal([1, 1], [.1,.7], [.1,.7])
        tiny = paired_signal([0,1], [.2,.7], [.2,.7])
        self.assertIsNone(one["auc"])
        self.assertIsNone(tiny["uncertainty"])
        self.assertEqual(tiny["gain"], 0)
        sites = {"A": one, "B": one}
        w, debt, audit = bridge_weights(sites, {"A": 1., "B": 0.}, {"A": .1})
        self.assertEqual(w, {"A": .5, "B": .5})
        self.assertAlmostEqual(debt["A"], .08)
        self.assertTrue(audit["B"]["all_signals_unavailable"])
        json.dumps((w, debt, audit), allow_nan=False)

    def test_resources_only_use_training_support(self):
        self.assertEqual(resource_scores({"A": (5,5),"B": (5,5)}), {"A": .5, "B": .5})
        self.assertEqual(resource_scores({"A": (9,1),"B": (5,5)}), {"A": 0., "B": 1.})


if __name__ == "__main__":
    unittest.main()
