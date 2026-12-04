"""Fashion-only benchmark kernels. No model selection or test scoring."""
from math import exp, log, sqrt

import torch
from torch import nn
from torch.nn import functional as F

from guards import check


class Early(nn.Module):
    def __init__(self):
        super().__init__()
        self.image = nn.Linear(2048, 256)
        self.text = nn.Linear(768, 256)
        self.classifier = nn.Sequential(nn.Linear(514, 256), nn.ReLU(), nn.Linear(256, 142))

    def forward(self, x, t, mask):
        return self.classifier(torch.cat((self.image(x) * mask[:, :1],
                                          self.text(t) * mask[:, 1:], mask.float()), dim=1))


class Joint(nn.Module):
    def __init__(self, seed):
        super().__init__()
        def branch(d):
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed)
                return nn.ModuleList([nn.Linear(d, 256), nn.Linear(256, 142)])
        self.image = branch(2048)
        self.text = branch(768)

    def branches(self, x, t, mask):
        z = torch.stack((self.image[0](x), self.text[0](t)), dim=1) * mask.unsqueeze(2)
        logits = torch.stack((self.image[1](z[:, 0]), self.text[1](z[:, 1])), dim=1)
        return z, logits

    def forward(self, x, t, mask):
        _, logits = self.branches(x, t, mask)
        weights = mask.float() / mask.sum(1, keepdim=True)
        return torch.logsumexp(logits.log_softmax(2) + weights.log().unsqueeze(2), dim=1)


def reliability(logits, temperatures, masks):
    with torch.no_grad():
        p = (logits.double() / temperatures.view(1, 2, 1)).softmax(2)
        r = (1 + (p * p.clamp_min(1e-15).log()).sum(2) / log(142)).clamp(0, 1) * masks
        disagreement = (p[:, 0] - p[:, 1]).abs().mean(1, keepdim=True) * masks.all(1, keepdim=True)
        return torch.cat((r, disagreement, masks), dim=1).float()


class Adaptive(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(5, 32), nn.ReLU(), nn.Linear(32, 2))
        self.classifier = nn.Sequential(nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, 142))

    def forward(self, z, logits, temperatures, mask):
        features = reliability(logits, temperatures, mask)
        weights = self.gate(features).masked_fill(~mask, float("-inf")).softmax(1)
        return self.classifier((z * weights.unsqueeze(2)).flatten(1))


def temperature_fit(logits, targets):
    """Golden section on CPU/float64, same 56 iterations and tie-break as accepted calibration."""
    logits, targets = logits.detach().cpu().double(), targets.cpu()
    def objective(log_t):
        return F.cross_entropy(logits / exp(log_t), targets).item()
    before = objective(0)
    low, high = -8., 8.
    ratio = (sqrt(5) - 1) / 2
    left, right = high - ratio * (high - low), low + ratio * (high - low)
    a, b = objective(left), objective(right)
    for _ in range(56):
        if a <= b:
            high, right, b = right, left, a
            left = high - ratio * (high - low)
            a = objective(left)
        else:
            low, left, a = left, right, b
            right = low + ratio * (high - low)
            b = objective(right)
    after, optimum = min(((before, 0.), (a, left), (b, right)), key=lambda v: (v[0], abs(v[1]), v[1]))
    check(after <= before and torch.isfinite(torch.tensor([before, after])).all().item(), "invalid calibration")
    return {"temperature": exp(optimum), "before_nll": before, "after_nll": after, "objective_calls": 59}


def represented_f1(logits, target):
    predictions = logits.argmax(1)
    matrix = torch.bincount(142 * target + predictions, minlength=142 ** 2).reshape(142, 142)
    true_count = matrix.sum(1)
    present = true_count > 0
    return (2 * matrix.diag()[present] / (true_count + matrix.sum(0))[present]).mean().item()
