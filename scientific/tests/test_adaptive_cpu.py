"""Hand-checkable scalar weighting and application-only temperature checks."""
import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional CPU PyTorch")
class AdaptiveTests(unittest.TestCase):
    def test_application(self):
        import torch
        from robust_mm.adaptive_example import example
        for dataset, width in (("fashion", 142), ("mmimdb", 23), ("n24news", 24)):
            with self.subTest(dataset=dataset):
                cold, warm = example(dataset, 0.5), example(dataset, 2.0)
                self.assertEqual(tuple(cold.logits.shape), (3, width))
                self.assertGreater(cold.alphas[0, 0], warm.alphas[0, 0])
                self.assertTrue(torch.equal(cold.alphas[1:], torch.eye(2)))
                self.assertEqual(cold.predictive_disagreement[1:].count_nonzero().item(), 0)
                self.assertTrue(torch.equal(cold.logits[:, 0], 2 * cold.alphas[:, 0]))
                self.assertTrue(torch.equal(cold.logits[:, 1], cold.alphas[:, 1]))
                self.assertEqual(cold.image_probabilities.dtype, torch.float64)
                self.assertFalse(cold.logits.requires_grad)

    def test_missing_and_scaled_domain(self):
        import torch
        from robust_mm.models.adaptive_cpu import AdaptiveDownstream
        from robust_mm.evaluation.task_metrics import N24NEWS_LABEL_SPACE_IDENTITY
        net = AdaptiveDownstream("n24news", label_space_identity=N24NEWS_LABEL_SPACE_IDENTITY)
        mask = torch.tensor([[True, False]])
        z, aux = torch.ones(1, 256), torch.ones(1, 24)
        with self.assertRaisesRegex(ValueError, "absent post-mask"):
            net(z, z, aux, aux, availability_mask=mask, image_temperature=1, text_temperature=1)
        with self.assertRaisesRegex(ValueError, "finite float64"):
            net(z, z*0, aux, aux, availability_mask=mask, image_temperature=5e-324, text_temperature=1)

