"""Original full-feature Adaptive downstream scoring on supplied synthetic branch outputs."""
from dataclasses import dataclass
from math import isfinite

import torch
from torch import Tensor, nn
from robust_mm.evaluation.adaptive_evidence import (
    FULL_MASK, AblationMask, branch_evidence, combine_evidence,
)
from robust_mm.models.unimodal import _DATASET_CONTRACTS


def masked_softmax_gate_weights(gate_logits: Tensor, availability: Tensor) -> Tensor:
    """Normalize gate logits over available modalities only, exactly.

    Unavailable logits are set to IEEE ``-inf`` before the two-way softmax.
    A second mask and renormalization is retained as the explicit postcondition
    of the original model.
    """

    if not isinstance(gate_logits, Tensor) or gate_logits.shape[-1:] != (2,):
        raise ValueError("gate_logits must have shape [batch, 2]")
    if gate_logits.ndim != 2 or gate_logits.shape[0] < 1:
        raise ValueError("gate_logits must have shape [batch, 2]")
    if not gate_logits.is_floating_point():
        raise TypeError("gate_logits must use a floating-point dtype")
    if not torch.isfinite(gate_logits).all().item():
        raise ValueError("gate_logits must contain only finite values")
    if not isinstance(availability, Tensor) or availability.dtype is not torch.bool:
        raise TypeError("availability must be a torch.bool tensor")
    if availability.shape != gate_logits.shape:
        raise ValueError("availability must have shape [batch, 2]")
    if availability.device != gate_logits.device:
        raise ValueError("availability must be on the gate-logit device")
    if torch.any(~availability.any(dim=1)).item():
        raise ValueError("each sample must have at least one available modality")

    logits32 = gate_logits.to(torch.float32)
    masked_logits = logits32.masked_fill(~availability, -torch.inf)
    weights = torch.softmax(masked_logits, dim=1)
    available_float = availability.to(torch.float32)
    weights = weights * available_float
    denominator = weights.sum(dim=1, keepdim=True)
    if not torch.isfinite(denominator).all().item() or torch.any(
        denominator <= 0.0
    ).item():
        raise RuntimeError("masked gate normalization produced an invalid denominator")
    weights = weights / denominator
    # ``where`` makes the exact-zero postcondition independent of future kernel
    # changes while retaining gradients only through available weights.
    return torch.where(availability, weights, torch.zeros_like(weights))


@dataclass(frozen=True, slots=True)
class AdaptiveFusionOutput:
    logits: Tensor
    image_auxiliary_logits: Tensor
    text_auxiliary_logits: Tensor
    image_probabilities: Tensor
    text_probabilities: Tensor
    reliabilities: Tensor
    predictive_disagreement: Tensor
    availability: Tensor
    features: Tensor
    gate_logits: Tensor
    alphas: Tensor
    image_z: Tensor
    text_z: Tensor
    image_contribution: Tensor
    text_contribution: Tensor
    classifier_input: Tensor
    feature_mask: AblationMask


def _validate_inputs(image_z, text_z, image_logits, text_logits, mask, width):
    tensors = (image_z, text_z, image_logits, text_logits)
    for tensor in tensors:
        if not isinstance(tensor, Tensor) or tensor.layout != torch.strided:
            raise TypeError("expected a dense strided tensor")
        if tensor.device.type != "cpu" or tensor.dtype != torch.float32:
            raise TypeError("branch tensors must be CPU float32")
        if tensor.ndim != 2 or not torch.isfinite(tensor).all().item():
            raise ValueError("branch tensors must be finite matrices")
    batch = image_z.shape[0]
    if batch < 1 or any(t.shape != (batch, w) for t, w in
                        zip(tensors, (256, 256, width, width), strict=True)):
        raise ValueError("invalid batch size, projected width or class width")
    if (not isinstance(mask, Tensor) or mask.dtype != torch.bool or
            mask.device.type != "cpu" or mask.layout != torch.strided):
        raise TypeError("expected a dense Boolean CPU availability mask")
    if mask.shape != (batch, 2) or not mask.any(1).all().item():
        raise ValueError("expected image/text availability with a present branch per row")
    for col, projection in enumerate((image_z, text_z)):
        if torch.any(projection[~mask[:, col]] != 0).item():
            raise ValueError("an absent post-mask projection must be zero")


def _validate_temperature(value, logits):
    if type(value) not in (int, float) or not isfinite(value) or value <= 0:
        raise ValueError("temperature must be a positive finite scalar")
    if not torch.isfinite(logits.detach().double() / value).all().item():
        raise ValueError("scaled logits exceed the finite float64 domain")


class AdaptiveDownstream(nn.Module):
    """Score paired post-mask projections and native branch logits with synthetic state."""

    def __init__(self, dataset, *, label_space_identity, run_seed=17):
        super().__init__()
        if dataset not in _DATASET_CONTRACTS:
            raise ValueError("unknown dataset")
        self.target_kind, output_dimension, label = _DATASET_CONTRACTS[dataset]
        if label_space_identity != label:
            raise ValueError("ordered label identity mismatch")
        if type(run_seed) is not int:
            raise TypeError("run_seed must be an integer")
        if torch.get_default_dtype() != torch.float32 or torch.get_default_device().type != "cpu":
            raise ValueError("construct under CPU float32 defaults")
        self.output_dimension = output_dimension
        self.feature_mask = FULL_MASK
        # Construction order and RNG isolation are part of the scientific identity.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(run_seed)
            gate_input = nn.Linear(5, 32, bias=True)
            gate_output = nn.Linear(32, 2, bias=True)
            classifier_hidden = nn.Linear(512, 256, bias=True)
            classifier_output = nn.Linear(256, output_dimension, bias=True)
        self.gate = nn.Sequential(gate_input, nn.ReLU(), gate_output)
        self.classifier = nn.Sequential(
            classifier_hidden, nn.ReLU(), classifier_output
        )

    def _apply_feature_mask(self, features: Tensor) -> Tensor:
        active = torch.zeros(5, dtype=torch.bool, device=features.device)
        active[list(self.feature_mask.active_indices)] = True
        replacements = torch.tensor(
            self.feature_mask.replacement_values,
            dtype=torch.float32,
            device=features.device,
        )
        return torch.where(active.unsqueeze(0), features, replacements.unsqueeze(0))

    @torch.inference_mode()
    def forward(self, image_z, text_z, image_logits, text_logits, *, availability_mask,
                image_temperature, text_temperature):
        _validate_inputs(image_z, text_z, image_logits, text_logits, availability_mask,
                         self.output_dimension)
        _validate_temperature(image_temperature, image_logits)
        _validate_temperature(text_temperature, text_logits)
        if torch.is_autocast_enabled("cpu") or any(
            p.dtype != torch.float32 or p.device.type != "cpu" for p in self.parameters()
        ):
            raise ValueError("scoring requires CPU float32 parameters without autocast")
        image_output = branch_evidence(image_logits, image_temperature, availability_mask, 0, self.target_kind)
        text_output = branch_evidence(text_logits, text_temperature, availability_mask, 1, self.target_kind)
        feature_output = combine_evidence(image_output, text_output, availability_mask)
        image_z, text_z = image_z.detach(), text_z.detach()
        raw_features = feature_output.values.detach().to(torch.float32)
        features = self._apply_feature_mask(raw_features).detach()
        gate_logits = self.gate(features)
        alphas = masked_softmax_gate_weights(gate_logits, availability_mask)
        image_contribution = torch.where(
            availability_mask[:, :1],
            alphas[:, :1] * image_z,
            torch.zeros_like(image_z),
        )
        text_contribution = torch.where(
            availability_mask[:, 1:],
            alphas[:, 1:] * text_z,
            torch.zeros_like(text_z),
        )
        classifier_input = torch.cat(
            [image_contribution, text_contribution], dim=1
        )
        logits = self.classifier(classifier_input)
        return AdaptiveFusionOutput(
            logits=logits,
            image_auxiliary_logits=image_logits.detach(),
            text_auxiliary_logits=text_logits.detach(),
            image_probabilities=feature_output.image_probabilities.detach(),
            text_probabilities=feature_output.text_probabilities.detach(),
            reliabilities=feature_output.reliabilities.detach(),
            predictive_disagreement=feature_output.predictive_disagreement.detach(),
            availability=availability_mask.detach(),
            features=features,
            gate_logits=gate_logits,
            alphas=alphas,
            image_z=image_z,
            text_z=text_z,
            image_contribution=image_contribution,
            text_contribution=text_contribution,
            classifier_input=classifier_input,
            feature_mask=self.feature_mask,
        )
