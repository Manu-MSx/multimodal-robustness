"""Small invented examples of availability and the historical normalization boundary."""
import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional CPU PyTorch")
class GMUTests(unittest.TestCase):
    def test_gate_weights_and_contributions(self):
        import torch
        from robust_mm.gmu_example import example
        for dataset, width in (("fashion", 142), ("mmimdb", 23), ("n24news", 24)):
            with self.subTest(dataset=dataset):
                out = example(dataset)
                self.assertEqual(tuple(out.logits.shape), (3, width))
                self.assertTrue(torch.all(out.gate == 0.5))
                self.assertEqual(out.modality_weights[:, :, 0].tolist(), [[0.5, 0.5], [1, 0], [0, 1]])
                self.assertTrue(torch.equal(out.fused, out.image_contribution + out.text_contribution))
                expected = torch.tensor([[2., 1.], [2., 0.], [0., 1.]]).tanh()
                expected[0] *= 0.5
                self.assertTrue(torch.equal(out.logits[:, :2], expected))
                self.assertEqual(out.logits[:, 2:].count_nonzero().item(), 0)

    def test_saturated_text_only(self):
        import torch
        from robust_mm.models.gmu import GatedMultimodalUnit
        from robust_mm.models.gmu_cpu import packaged_config, score_features
        model = GatedMultimodalUnit(packaged_config("fashion"), seed=3)
        state = {k: torch.zeros_like(v) for k, v in model.state_dict().items()}
        state["gate_layer.bias"][0] = 1024
        model.load_state_dict(state, strict=True)
        out = score_features(model, torch.zeros(1, 2048), torch.zeros(1, 768),
                             availability_mask=torch.tensor([[False, True]]))
        self.assertEqual(out.gate[0, 0].item(), 1)
        self.assertTrue(torch.isnan(out.modality_weights[0, :, 0]).all())
        self.assertTrue(torch.isnan(out.logits).all())

