"""A hand-checkable ordinary GMU with invented weights and features."""
import torch

from robust_mm.models.gmu import GatedMultimodalUnit
from robust_mm.models.gmu_cpu import packaged_config, score_features


def example(dataset):
    model = GatedMultimodalUnit(packaged_config(dataset), seed=17).eval()
    state = {k: torch.zeros_like(v) for k, v in model.state_dict().items()}
    # Each stream reaches a different classifier coordinate. The raw gate is 0.5.
    state["image_projection.weight"][0, 0] = 1
    state["text_projection.weight"][1, 0] = 1
    state["image_state.weight"][0, 0] = 1
    state["text_state.weight"][1, 1] = 1
    state["classifier.weight"][0, 0] = 1
    state["classifier.weight"][1, 1] = 1
    model.load_state_dict(state, strict=True)
    image = torch.zeros(3, 2048)
    text = torch.zeros(3, 768)
    image[:, 0], text[:, 0] = 2, 1
    mask = torch.tensor([[True, True], [True, False], [False, True]])
    return score_features(model, image, text, availability_mask=mask)


def main():
    for dataset in ("fashion", "n24news", "mmimdb"):
        scores = example(dataset).logits
        if not torch.isfinite(scores).all():
            raise ValueError("The example requires finite logits for a decision")
        if dataset == "mmimdb":
            decisions = [row.nonzero().flatten().tolist() for row in scores.sigmoid() >= 0.55]
        else:
            decisions = scores.argmax(dim=1).tolist()
        print(f"{dataset} {list(scores.shape)} {decisions}")


if __name__ == "__main__":
    main()

