"""Hand-checkable five-seed examples for the original paired tests."""
import math
import unittest

from robust_mm.evaluation.statistics import holm_adjust, paired_seed_inference


class PairedInferenceTests(unittest.TestCase):
    def test_ordinary_five_differences(self):
        result = paired_seed_inference([0.01, 0.03, 0.02, 0.04, 0.05], margin=0.02)
        se = math.sqrt(0.00025 / 5)
        self.assertAlmostEqual(result["mean_difference"], 0.03)
        self.assertAlmostEqual(result["sample_sd"], math.sqrt(0.00025))
        self.assertAlmostEqual(result["t_statistic"], 0.03 / se)
        self.assertAlmostEqual(result["two_sided_95_interval"][1], 0.03 + 2.7764451052 * se)
        self.assertAlmostEqual(result["one_sided_95_lower_bound"], 0.03 - 2.1318467863 * se)
        self.assertTrue(result["point_estimate_reaches_margin"])
        self.assertFalse(result["evidence_beyond_margin"])

    def test_identical_seed_differences(self):
        for value, t, p in ((0.0, 0.0, 1.0), (0.25, math.inf, 0.0), (-0.25, -math.inf, 1.0)):
            with self.subTest(value=value):
                result = paired_seed_inference([value] * 5, margin=0.02)
                self.assertEqual(result["sample_sd"], 0.0)
                self.assertEqual(result["t_statistic"], t)
                self.assertEqual(result["raw_one_sided_p"], p)
                self.assertEqual(result["two_sided_95_interval"], [value, value])
                self.assertEqual(result["one_sided_95_lower_bound"], value)
                self.assertTrue(result["degenerate_zero_variance"])

    def test_invalid_vectors(self):
        for values in ([1.0] * 4, [1.0] * 6, [1.0] * 4 + [math.nan], [1.0] * 4 + [math.inf]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                paired_seed_inference(values, margin=0.02)

    def test_holm_tied_order_and_monotonicity(self):
        rows = holm_adjust({"b": 0.01, "a": 0.01, "c": 0.03, "d": 0.04})
        self.assertEqual([r["canonical_comparison_id"] for r in rows], list("abcd"))
        self.assertEqual([r["holm_adjusted_p"] for r in rows], [0.04, 0.04, 0.06, 0.06])
        self.assertEqual([r["reject_at_alpha_0_05"] for r in rows], [True, True, False, False])

    def test_invalid_holm_input(self):
        for inputs in ({}, {"x": -0.01}, {"x": 1.01}, {"x": math.nan}, {"x": math.inf}):
            with self.subTest(inputs=inputs), self.assertRaises(ValueError):
                holm_adjust(inputs)

