"""Route two invented feature coordinates through an explicitly specified toy state."""
import torch

from robust_mm.models.early_cpu import packaged_config, score_features
from robust_mm.models.early_fusion import EarlyFusionClassifier


def example(dataset):
    model = EarlyFusionClassifier(packaged_config(dataset), seed=17).eval()
    state = {key: torch.zeros_like(value) for key, value in model.state_dict().items()}
    state["image_projection.weight"][0, 0] = 1
    state["text_projection.weight"][0, 0] = 1
    state["classifier.0.weight"][0, 0] = 1
    state["classifier.0.weight"][1, 256] = 1
    state["classifier.2.weight"][0, 0] = 1
    state["classifier.2.weight"][1, 1] = 1
    model.load_state_dict(state, strict=True)

    image = torch.zeros(3, 2048)
    text = torch.zeros(3, 768)
    image[:, 0], text[:, 0] = 2, 1
    mask = torch.tensor([[True, True], [True, False], [False, True]])
    return score_features(model, image, text, availability_mask=mask)


def main():
    for dataset in ("fashion", "n24news", "mmimdb"):
        scores = example(dataset).logits
        if dataset == "mmimdb":
            # The threshold is chosen solely for this invented example.
            decisions = [row.nonzero().flatten().tolist() for row in scores.sigmoid() >= 0.7]
        else:
            decisions = scores.argmax(dim=1).tolist()
        print(f"{dataset} {list(scores.shape)} {decisions}")


if __name__ == "__main__":
    main()

