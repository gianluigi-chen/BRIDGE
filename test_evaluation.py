import unittest
from evaluation import select_validation, summarize


class EvaluationTests(unittest.TestCase):
    def test_inclusive_margin_tie_and_rejection(self):
        mask = [True, False]
        ref = [[.79, .81], [.80, .80]]
        local = [.7, .75]
        candidate = [[.94, .60], [.84, .74], [.84, .76], [.81, .83]]
        self.assertEqual(select_validation(ref, candidate, local, mask),
                         {"fedprox": 1, "bridge": 2})
        self.assertIsNone(select_validation(ref, candidate[:1], local, mask)["bridge"])

    def test_paired_definitions(self):
        s = summarize([[.7, .7]], [[.65, .8]], [[.75,.7]], [True, False])
        self.assertAlmostEqual(s["priority_minus_other"], .2)
        self.assertAlmostEqual(s["comparator"]["negative_fraction"], .5)
        self.assertAlmostEqual(s["comparator"]["mean_loss"], .025)
        self.assertEqual(s["bridge"]["negative_fraction"], 0)
        self.assertAlmostEqual(s["difference_of_mean_minima"], .05)

    def test_minimum_is_taken_within_each_seed(self):
        s = summarize([[.5,.5]]*2, [[.6,.8],[.8,.6]], [[.7,.7]]*2, [True, False])
        self.assertAlmostEqual(s["difference_of_mean_minima"], .1)

    def test_bad_inputs(self):
        for x in ([[.6]], [[.2, float('nan')]], [], [[.2, .6]]*2):
            with self.assertRaises(ValueError):
                summarize([[.5, .5]], x, [[.6, .6]], [True, False])


if __name__ == "__main__":
    unittest.main()
