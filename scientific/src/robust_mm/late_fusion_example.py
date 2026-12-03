"""Invented branch logits for one single-label and one multilabel task."""
import torch

from robust_mm.models.late_fusion import combine_logits


def main():
    mask = torch.tensor([[True, True], [True, False], [False, True]])
    image = torch.zeros(3, 24)
    text = torch.zeros_like(image)
    image[:, 2] = 4
    text[:, 7] = 7
    news = combine_logits(image, text, mask, dataset="n24news")
    print("Invented news rows (both, image, text), predicted class:", news.logits.argmax(1).tolist())
    print("Image/text weights:", news.weights.tolist())

    poster = torch.full((1, 23), -4.0)
    description = poster.clone()
    poster[0, :2] = 4
    description[0, 1:3] = 4
    film = combine_logits(poster, description, mask[:1], dataset="mmimdb")
    threshold = 0.6
    decisions = torch.sigmoid(film.logits[0]) >= threshold
    print("Invented film labels at threshold 0.6:", decisions.nonzero().flatten().tolist())


if __name__ == "__main__":
    main()
