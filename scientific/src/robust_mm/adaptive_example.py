"""An invented two-branch example for each original Adaptive task."""
import torch

from robust_mm.models.adaptive_cpu import AdaptiveDownstream
from robust_mm.models.unimodal import _DATASET_CONTRACTS


def example(dataset, image_temperature=1.0):
    _, width, labels = _DATASET_CONTRACTS[dataset]
    model = AdaptiveDownstream(dataset, label_space_identity=labels).eval()
    state = {key: torch.zeros_like(value) for key, value in model.state_dict().items()}
    # Reward the corresponding branch's entropy-derived evidence.
    for i in range(2):
        state["gate.0.weight"][i, i] = 1
        state["gate.2.weight"][i, i] = 2
        state["classifier.0.weight"][i, 256 * i] = 1
        state["classifier.2.weight"][i, i] = 1
    model.load_state_dict(state, strict=True)
    mask = torch.tensor([[True, True], [True, False], [False, True]])
    image_z = torch.zeros(3, 256)
    text_z = torch.zeros_like(image_z)
    image_z[:, 0] = mask[:, 0].float() * 2
    text_z[:, 0] = mask[:, 1].float()
    image_logits = torch.zeros(3, width)
    text_logits = torch.zeros_like(image_logits)
    image_logits[:, 0] = 5
    text_logits[:, 1] = 1
    return model(image_z, text_z, image_logits, text_logits, availability_mask=mask,
                 image_temperature=image_temperature, text_temperature=1.0)


if __name__ == "__main__":
    for dataset in ("fashion", "n24news", "mmimdb"):
        for temperature in (0.5, 2.0):
            output = example(dataset, temperature)
            if not torch.isfinite(output.logits).all():
                raise ArithmeticError("nonfinite synthetic scores")
            print(dataset, "image temperature", temperature, "both-present weights",
                  output.alphas[0].tolist(), "native scores", list(output.logits.shape))

