"""Hand-checkable, invented inputs. Tensor tests require the optional CPU dependency."""
import unittest
from importlib.util import find_spec

if find_spec("torch") is not None:
    import torch

    from robust_mm.models.late_fusion import combine_logits


@unittest.skipUnless(find_spec("torch") is not None, "optional CPU Torch dependency")
class LateFusionTests(unittest.TestCase):
    def test_conflict_and_missing_modalities(self):
        image = torch.zeros(3, 24)
        text = image.clone()
        image[:, 2] = 4
        text[:, 7] = 7
        mask = torch.tensor([[True, True], [True, False], [False, True]])
        result = combine_logits(image, text, mask, dataset="n24news")
        self.assertEqual(result.weights.tolist(), [[.5, .5], [1., 0.], [0., 1.]])
        self.assertEqual(result.logits.argmax(1).tolist(), [7, 2, 7])
        self.assertTrue(torch.equal(result.fused_probabilities[1], image[1].softmax(0)))

    def test_native_scores_with_saturated_probabilities(self):
        image = torch.full((1, 142), -1000.)
        image[0, 0] = 1000.
        mask = torch.tensor([[True, False]])
        out = combine_logits(image, -image, mask, dataset="fashion")
        self.assertEqual(out.fused_probabilities[0, 1].item(), 0.)
        self.assertEqual(out.logits[0, 1].item(), -2000.)
        scores = torch.full((1, 23), -1000.)
        scores[0, 1] = 1000.
        out = combine_logits(scores, -scores, mask, dataset="mmimdb")
        self.assertTrue(torch.equal(out.logits, scores))
        self.assertEqual(out.fused_probabilities[0, :2].tolist(), [0., 1.])

    def test_explicit_multilabel_threshold(self):
        logits = torch.zeros(1, 23)
        out = combine_logits(logits, logits, torch.tensor([[True, True]]), dataset="mmimdb")
        self.assertTrue((out.logits == 0).all())
        self.assertTrue((out.logits.sigmoid() >= .5).all())
        self.assertFalse((out.logits.sigmoid() >= .6).any())

    def test_invalid_inputs(self):
        x = torch.zeros(2, 23)
        m = torch.tensor([[False, True], [True, True]])
        nonfinite = x.clone()
        nonfinite[0, 0] = float("nan")
        cases = [
            ("rank", x[0], x, m, "mmimdb", ValueError),
            ("different widths", x, x[:, :2], m, "mmimdb", ValueError),
            ("dataset width", x, x, m, "fashion", ValueError),
            ("batch mismatch", x, x[:1], m, "mmimdb", ValueError),
            ("empty batch", x[:0], x[:0], m[:0], "mmimdb", ValueError),
            ("unsupported task", x, x, m, "regression", ValueError),
            ("wrong logit precision", x.double(), x, m, "mmimdb", TypeError),
            ("integer logits", x.int(), x.int(), m, "mmimdb", TypeError),
            ("non-tensor branch", [], x, m, "mmimdb", TypeError),
            ("non-tensor mask", x, x, [1, 0], "mmimdb", TypeError),
            ("numeric mask", x, x, m.int(), "mmimdb", TypeError),
            ("nonbinary mask", x, x, m.float() + 1, "mmimdb", TypeError),
            ("mask shape", x, x, m[:, :1], "mmimdb", ValueError),
            ("mask batch", x, x, m[:1], "mmimdb", ValueError),
            ("both missing", x, x, torch.tensor([[True, True], [False, False]]), "mmimdb", ValueError),
            ("masked NaN", nonfinite, x, m, "mmimdb", ValueError),
            ("infinity", x, x + float("inf"), m, "mmimdb", ValueError),
            ("non-CPU", x.to("meta"), x, m, "mmimdb", ValueError),
            ("non-CPU mask", x, x, m.to("meta"), "mmimdb", ValueError),
            ("sparse layout", x.to_sparse(), x, m, "mmimdb", ValueError),
        ]
        for label, image, text, mask, dataset, error in cases:
            with self.subTest(case=label), self.assertRaises(error):
                combine_logits(image, text, mask, dataset=dataset)

