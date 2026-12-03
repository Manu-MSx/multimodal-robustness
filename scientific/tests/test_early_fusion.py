"""Small synthetic CPU examples, with no external assets."""
import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional CPU PyTorch")
class EarlyFusionTests(unittest.TestCase):
    def test_synthetic_paths(self):
        import torch
        from robust_mm.early_fusion_example import example
        for dataset, width in (("fashion", 142), ("mmimdb", 23), ("n24news", 24)):
            with self.subTest(dataset=dataset):
                out = example(dataset)
                self.assertEqual(tuple(out.logits.shape), (3, width))
                self.assertEqual(out.logits[:, :2].tolist(), [[2, 1], [2, 0], [0, 1]])
                self.assertEqual(torch.count_nonzero(out.logits[:, 2:]).item(), 0)
                self.assertEqual(out.fused[:, -2:].tolist(), [[1, 1], [1, 0], [0, 1]])
                self.assertFalse(out.logits.requires_grad)

    def test_domain_and_mask(self):
        import torch
        from robust_mm.models.early_cpu import packaged_config, score_features
        from robust_mm.models.early_fusion import EarlyFusionClassifier
        model = EarlyFusionClassifier(packaged_config("fashion"), seed=0)
        x, y = torch.zeros(1, 2048), torch.zeros(1, 768)
        with self.assertRaises(ValueError):
            score_features(model, x, y, availability_mask=torch.zeros(1, 2, dtype=torch.bool))
        with self.assertRaises(TypeError):
            score_features(model, x.double(), y, availability_mask=torch.ones(1, 2, dtype=torch.bool))

