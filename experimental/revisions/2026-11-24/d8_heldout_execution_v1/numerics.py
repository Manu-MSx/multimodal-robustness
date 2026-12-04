"""Verbatim evaluation equations extracted from three content-pinned parent modules."""

from math import log

import math, json, hashlib

from types import SimpleNamespace

import torch

from torch import nn

from torch.nn import functional as F

from bound import need as require

CONTROL="matched_late"

u=SimpleNamespace(CONTROL=CONTROL)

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

class Adaptive(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(5, 32), nn.ReLU(), nn.Linear(32, 2))
        self.classifier = nn.Sequential(nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, 142))

    def forward(self, z, logits, temperatures, mask):
        features = reliability(logits, temperatures, mask)
        weights = self.gate(features).masked_fill(~mask, float("-inf")).softmax(1)
        return self.classifier((z * weights.unsqueeze(2)).flatten(1))

def reliability(logits, temperatures, masks):
    with torch.no_grad():
        p = (logits.double() / temperatures.view(1, 2, 1)).softmax(2)
        r = (1 + (p * p.clamp_min(1e-15).log()).sum(2) / log(142)).clamp(0, 1) * masks
        disagreement = (p[:, 0] - p[:, 1]).abs().mean(1, keepdim=True) * masks.all(1, keepdim=True)
        return torch.cat((r, disagreement, masks), dim=1).float()

def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("ascii")

def state_digest(model):
    h = hashlib.sha256()
    for key, tensor in sorted(model.state_dict().items()):
        array = tensor.detach().cpu().contiguous().numpy()
        h.update(canonical([key, str(array.dtype), list(array.shape)]))
        h.update(array.tobytes())
    return h.hexdigest()

def forward(arm, model, producer, temperatures, x, t, mask):
    if arm.startswith("late_"):
        _, raw = model.branches(x, t, mask)
        weights = mask.float() / mask.float().sum(1, keepdim=True)
        components = torch.stack([F.log_softmax(raw[:, i], dim=1) for i in range(2)], dim=1)
        log_weights = torch.where(weights > 0, weights.log(), -torch.inf)
        return torch.logsumexp(components + log_weights.unsqueeze(2), 1)
    if arm in ("adaptive_dropout", CONTROL):
        require(not producer.training and not any(p.requires_grad for p in producer.parameters()),
                "producer must be frozen in evaluation mode")
        with torch.no_grad():
            z, raw = producer.branches(x, t, mask)
        if arm == CONTROL:
            # Packet 059A _late_logits, distinct from joint Late's log-sum-exp training path.
            weights = mask.float() / mask.sum(1, keepdim=True)
            p = weights[:, :1] * raw[:, 0].softmax(1) + weights[:, 1:] * raw[:, 1].softmax(1)
            return p.clamp_min(1e-15).log()
        features = reliability(raw, temperatures, mask)
        weights = model.gate(features).masked_fill(~mask, -torch.inf).softmax(1) * mask.float()
        # Historical gate explicitly renormalizes after the softmax and re-applies exact zeros.
        weights = torch.where(mask, weights / weights.sum(1, keepdim=True), 0.)
        return model.classifier((z * weights.unsqueeze(2)).flatten(1))
    return model(x, t, mask)

def independent_forward(arm, states, temperatures, x, t, mask):
    """Use state tensors and explicit affine maps; do not call the trained module's forward."""
    def lin(value, sd, key):
        return F.linear(value, sd[key+".weight"], sd[key+".bias"])
    def mlp(value, sd, key):
        return lin(F.relu(lin(value, sd, key+".0")), sd, key+".2")
    state = states[arm] if arm != u.CONTROL else states["late_clean"]
    if arm.startswith("early"):
        zi = torch.where(mask[:, :1], lin(x, state, "image"), 0.)
        zt = torch.where(mask[:, 1:], lin(t, state, "text"), 0.)
        return mlp(torch.cat([zi, zt, mask.float()], dim=1), state, "classifier")
    prod = state if arm.startswith("late_") else states["late_clean"]
    zi = torch.where(mask[:, :1], lin(x, prod, "image.0"), 0.)
    zt = torch.where(mask[:, 1:], lin(t, prod, "text.0"), 0.)
    li, lt = lin(zi, prod, "image.1"), lin(zt, prod, "text.1")
    weights = mask.float() / mask.float().sum(1, keepdim=True)
    if arm.startswith("late_"):
        components = torch.stack([li.log_softmax(1), lt.log_softmax(1)], 1)
        return torch.logsumexp(components + weights.log().unsqueeze(2), 1)
    if arm == u.CONTROL:
        return (weights[:, :1]*li.softmax(1) + weights[:, 1:]*lt.softmax(1)).clamp_min(1e-15).log()
    pi, pt = (li.double()/temperatures[0]).softmax(1), (lt.double()/temperatures[1]).softmax(1)
    def reliability(p):
        entropy = -(p*p.clamp_min(1e-15).log()).sum(1)
        return (1-entropy/math.log(142)).clamp(0,1)
    features = torch.stack([reliability(pi)*mask[:,0], reliability(pt)*mask[:,1],
                           (pi-pt).abs().mean(1)*mask.all(1), mask[:,0], mask[:,1]],1).float()
    gate = mlp(features, state, "gate").masked_fill(~mask,-torch.inf).softmax(1)*mask.float()
    gate = torch.where(mask, gate/gate.sum(1,keepdim=True), 0.)
    return mlp(torch.cat([zi*gate[:,:1], zt*gate[:,1:]],1), state, "classifier")
