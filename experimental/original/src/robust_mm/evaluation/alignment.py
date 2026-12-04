"""Deterministic representation-alignment measurements for Packet 053.

The module evaluates existing 256-dimensional projected representations.  It
does not train models, run InfoNCE, generate embeddings, or interpret greater
alignment as greater task utility.  Missing-modality alignment is undefined,
and semantic-conflict retrieval is explicitly not applicable.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
import hashlib
import json
import re

import torch
from torch import Tensor
from torch.nn import functional as F


PROJECTION_DIMENSION = 256
CKA_MAX_SAMPLES = 2000
SHUFFLE_PROTOCOL = "alignment-shuffle-v1"
CKA_PROTOCOL = "cka-v1"
_MISSING_CONDITIONS = frozenset({"missing_image", "missing_text"})
_SEMANTIC_CONFLICT_CONDITIONS = frozenset({"wrong_image", "wrong_text"})
_SHA256 = re.compile(r"[0-9a-f]{64}")


class AlignmentStatus(str, Enum):
    """Scientific definedness of one alignment measurement."""

    DEFINED = "defined"
    UNDEFINED_MISSING_MODALITY = "undefined_missing_modality"
    UNDEFINED_EMPTY = "undefined_empty"
    UNDEFINED_INSUFFICIENT_PAIRS = "undefined_insufficient_pairs"
    UNDEFINED_DEGENERATE = "undefined_degenerate"
    NOT_APPLICABLE_SEMANTIC_CONFLICT = "not_applicable_semantic_conflict"


@dataclass(frozen=True, slots=True)
class ShuffleReference:
    protocol: str
    dataset_id: str
    split_manifest_sha256: str
    ordered_sample_ids: tuple[str, ...]
    shuffled_text_sample_ids: tuple[str, ...]
    ordered_membership_sha256: str
    shuffle_identity_sha256: str


@dataclass(frozen=True, slots=True)
class CosineGapResult:
    condition_id: str
    status: AlignmentStatus
    eligible_count: int
    paired_cosine_mean: float | None
    shuffled_cosine_mean: float | None
    cosine_gap: float | None
    shuffle_identity_sha256: str | None
    ordered_membership_sha256: str | None


@dataclass(frozen=True, slots=True)
class RetrievalDirectionResult:
    recall_at_1: float
    recall_at_5: float
    recall_at_10: float
    mean_reciprocal_rank: float


@dataclass(frozen=True, slots=True)
class BidirectionalRetrievalResult:
    condition_id: str
    status: AlignmentStatus
    candidate_count: int
    image_to_text: RetrievalDirectionResult | None
    text_to_image: RetrievalDirectionResult | None


@dataclass(frozen=True, slots=True)
class CKAMembership:
    protocol: str
    dataset_id: str
    split_manifest_sha256: str
    selected_sample_ids: tuple[str, ...]
    selected_membership_sha256: str
    membership_identity_sha256: str


@dataclass(frozen=True, slots=True)
class ResolvedCKAMembership:
    used_sample_ids: tuple[str, ...]
    row_indices: tuple[int, ...]
    excluded_sample_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class LinearCKAResult:
    condition_id: str
    status: AlignmentStatus
    value: float | None
    membership_identity_sha256: str
    selected_count: int
    used_sample_ids: tuple[str, ...]
    excluded_sample_ids: tuple[str, ...]


def _canonical_json_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _sha256(value: object) -> str:
    return hashlib.sha256(_canonical_json_bytes(value)).hexdigest()


def _require_nonempty(value: object, *, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _require_sha256(value: object, *, name: str) -> str:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ValueError(f"{name} must be a lowercase 64-character SHA-256 digest")
    return value


def _sample_ids(value: Sequence[str], *, name: str) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{name} must be a sequence of sample IDs")
    result = tuple(value)
    if any(not isinstance(item, str) or not item for item in result):
        raise ValueError(f"{name} must contain non-empty string sample IDs")
    if len(set(result)) != len(result):
        raise ValueError(f"{name} must contain unique sample IDs")
    return result


def _identity_order(
    sample_ids: tuple[str, ...],
    *,
    protocol: str,
    dataset_id: str,
    split_manifest_sha256: str,
) -> tuple[str, ...]:
    def key(sample_id: str) -> tuple[str, str]:
        digest = _sha256(
            {
                "protocol": protocol,
                "dataset_id": dataset_id,
                "split_manifest_hash": split_manifest_sha256,
                "sample_id": sample_id,
            }
        )
        return digest, sample_id

    return tuple(sorted(sample_ids, key=key))


def build_shuffle_reference(
    sample_ids: Sequence[str],
    *,
    dataset_id: str,
    split_manifest_sha256: str,
) -> ShuffleReference:
    """Build the seed-independent canonical cyclic derangement."""

    ids = _sample_ids(sample_ids, name="sample_ids")
    dataset = _require_nonempty(dataset_id, name="dataset_id")
    split = _require_sha256(
        split_manifest_sha256, name="split_manifest_sha256"
    )
    if len(ids) < 2:
        raise ValueError("alignment shuffle requires at least two eligible samples")
    ordered = _identity_order(
        ids,
        protocol=SHUFFLE_PROTOCOL,
        dataset_id=dataset,
        split_manifest_sha256=split,
    )
    shuffled = ordered[1:] + ordered[:1]
    ordered_membership_sha256 = _sha256(list(ordered))
    shuffle_identity_sha256 = _sha256(
        {
            "protocol": SHUFFLE_PROTOCOL,
            "dataset_id": dataset,
            "split_manifest_hash": split,
            "ordered_membership_sha256": ordered_membership_sha256,
        }
    )
    return ShuffleReference(
        protocol=SHUFFLE_PROTOCOL,
        dataset_id=dataset,
        split_manifest_sha256=split,
        ordered_sample_ids=ordered,
        shuffled_text_sample_ids=shuffled,
        ordered_membership_sha256=ordered_membership_sha256,
        shuffle_identity_sha256=shuffle_identity_sha256,
    )


def _validate_inputs(
    image_representations: Tensor,
    text_representations: Tensor,
    *,
    image_sample_ids: Sequence[str],
    text_sample_ids: Sequence[str],
    availability_mask: Tensor,
    condition_id: str,
) -> tuple[tuple[str, ...], Tensor]:
    for name, value in (
        ("image_representations", image_representations),
        ("text_representations", text_representations),
    ):
        if not isinstance(value, Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if value.layout != torch.strided or value.ndim != 2:
            raise ValueError(f"{name} must be a dense rank-2 tensor")
        if value.shape[1] != PROJECTION_DIMENSION:
            raise ValueError(
                f"{name} projection width must be {PROJECTION_DIMENSION}"
            )
        if not value.is_floating_point():
            raise TypeError(f"{name} must use a floating-point dtype")
        if not torch.isfinite(value).all().item():
            raise ValueError(f"{name} must contain only finite values")

    if image_representations.shape != text_representations.shape:
        raise ValueError("image and text representations must have the same shape")
    if image_representations.device != text_representations.device:
        raise ValueError("image and text representations must be on the same device")
    if image_representations.dtype != text_representations.dtype:
        raise ValueError("image and text representations must use the same dtype")

    image_ids = _sample_ids(image_sample_ids, name="image_sample_ids")
    text_ids = _sample_ids(text_sample_ids, name="text_sample_ids")
    if image_ids != text_ids:
        raise ValueError("image and text must have the same ordered sample IDs")
    if len(image_ids) != image_representations.shape[0]:
        raise ValueError("sample ID count must match representation rows")

    if not isinstance(availability_mask, Tensor):
        raise TypeError("availability_mask must be a torch.Tensor")
    if availability_mask.dtype is not torch.bool:
        raise TypeError("availability_mask must use torch.bool")
    if availability_mask.shape != (len(image_ids), 2):
        raise ValueError("availability_mask must have shape [samples, 2]")
    if availability_mask.device != image_representations.device:
        raise ValueError(
            "availability_mask must be on the same device as representations"
        )
    _require_nonempty(condition_id, name="condition_id")
    return image_ids, availability_mask.all(dim=1)


def _require_nonzero_rows(name: str, value: Tensor) -> None:
    if torch.any(torch.linalg.vector_norm(value, ord=2, dim=1) == 0).item():
        raise ValueError(f"{name} eligible rows must have non-zero L2 norm")


def _undefined_cosine(
    condition_id: str, status: AlignmentStatus, *, eligible_count: int
) -> CosineGapResult:
    return CosineGapResult(
        condition_id=condition_id,
        status=status,
        eligible_count=eligible_count,
        paired_cosine_mean=None,
        shuffled_cosine_mean=None,
        cosine_gap=None,
        shuffle_identity_sha256=None,
        ordered_membership_sha256=None,
    )


def compute_cosine_gap(
    image_representations: Tensor,
    text_representations: Tensor,
    *,
    image_sample_ids: Sequence[str],
    text_sample_ids: Sequence[str],
    availability_mask: Tensor,
    dataset_id: str,
    split_manifest_sha256: str,
    condition_id: str,
) -> CosineGapResult:
    """Return paired and canonical-shuffled cosine means and their gap."""

    sample_ids, eligible = _validate_inputs(
        image_representations,
        text_representations,
        image_sample_ids=image_sample_ids,
        text_sample_ids=text_sample_ids,
        availability_mask=availability_mask,
        condition_id=condition_id,
    )
    if condition_id in _MISSING_CONDITIONS:
        return _undefined_cosine(
            condition_id,
            AlignmentStatus.UNDEFINED_MISSING_MODALITY,
            eligible_count=0,
        )

    row_indices = torch.nonzero(eligible, as_tuple=False).flatten()
    eligible_count = int(row_indices.numel())
    if eligible_count < 2:
        return _undefined_cosine(
            condition_id,
            AlignmentStatus.UNDEFINED_INSUFFICIENT_PAIRS,
            eligible_count=eligible_count,
        )
    ids = tuple(sample_ids[index] for index in row_indices.tolist())
    image = image_representations.index_select(0, row_indices)
    text = text_representations.index_select(0, row_indices)
    _require_nonzero_rows("image_representations", image)
    _require_nonzero_rows("text_representations", text)
    normalized_image = F.normalize(image, p=2, dim=1)
    normalized_text = F.normalize(text, p=2, dim=1)
    paired_mean = float((normalized_image * normalized_text).sum(dim=1).mean().item())

    reference = build_shuffle_reference(
        ids,
        dataset_id=dataset_id,
        split_manifest_sha256=split_manifest_sha256,
    )
    index_by_id = {sample_id: index for index, sample_id in enumerate(ids)}
    image_order = torch.tensor(
        [index_by_id[item] for item in reference.ordered_sample_ids],
        dtype=torch.int64,
        device=image.device,
    )
    text_order = torch.tensor(
        [index_by_id[item] for item in reference.shuffled_text_sample_ids],
        dtype=torch.int64,
        device=text.device,
    )
    shuffled_mean = float(
        (
            normalized_image.index_select(0, image_order)
            * normalized_text.index_select(0, text_order)
        )
        .sum(dim=1)
        .mean()
        .item()
    )
    return CosineGapResult(
        condition_id=condition_id,
        status=AlignmentStatus.DEFINED,
        eligible_count=eligible_count,
        paired_cosine_mean=paired_mean,
        shuffled_cosine_mean=shuffled_mean,
        cosine_gap=paired_mean - shuffled_mean,
        shuffle_identity_sha256=reference.shuffle_identity_sha256,
        ordered_membership_sha256=reference.ordered_membership_sha256,
    )


def _directional_retrieval(
    query: Tensor,
    gallery: Tensor,
    *,
    sample_ids: tuple[str, ...],
    chunk_size: int,
) -> RetrievalDirectionResult:
    count = len(sample_ids)
    normalized_query = F.normalize(query, p=2, dim=1)
    normalized_gallery = F.normalize(gallery, p=2, dim=1)
    lexical_rank = {item: rank for rank, item in enumerate(sorted(sample_ids))}
    candidate_priority = torch.tensor(
        [lexical_rank[item] for item in sample_ids],
        dtype=torch.int64,
        device=query.device,
    )
    ranks: list[Tensor] = []
    for start in range(0, count, chunk_size):
        stop = min(start + chunk_size, count)
        similarity = normalized_query[start:stop] @ normalized_gallery.transpose(0, 1)
        target_columns = torch.arange(start, stop, device=query.device)
        local_rows = torch.arange(stop - start, device=query.device)
        target_scores = similarity[local_rows, target_columns]
        higher = (similarity > target_scores.unsqueeze(1)).sum(dim=1)
        target_priority = candidate_priority.index_select(0, target_columns)
        tied_before = (
            (similarity == target_scores.unsqueeze(1))
            & (candidate_priority.unsqueeze(0) < target_priority.unsqueeze(1))
        ).sum(dim=1)
        ranks.append(1 + higher + tied_before)
    all_ranks = torch.cat(ranks).to(dtype=torch.float64)

    def recall(requested_k: int) -> float:
        effective_k = min(requested_k, count)
        return float((all_ranks <= effective_k).to(torch.float64).mean().item())

    return RetrievalDirectionResult(
        recall_at_1=recall(1),
        recall_at_5=recall(5),
        recall_at_10=recall(10),
        mean_reciprocal_rank=float((1.0 / all_ranks).mean().item()),
    )


def compute_bidirectional_retrieval(
    image_representations: Tensor,
    text_representations: Tensor,
    *,
    image_sample_ids: Sequence[str],
    text_sample_ids: Sequence[str],
    availability_mask: Tensor,
    condition_id: str,
    chunk_size: int = 1024,
) -> BidirectionalRetrievalResult:
    """Compute exact bounded-memory retrieval in both modality directions."""

    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("chunk_size must be an integer >= 1")
    sample_ids, eligible = _validate_inputs(
        image_representations,
        text_representations,
        image_sample_ids=image_sample_ids,
        text_sample_ids=text_sample_ids,
        availability_mask=availability_mask,
        condition_id=condition_id,
    )
    if condition_id in _MISSING_CONDITIONS:
        return BidirectionalRetrievalResult(
            condition_id=condition_id,
            status=AlignmentStatus.UNDEFINED_MISSING_MODALITY,
            candidate_count=0,
            image_to_text=None,
            text_to_image=None,
        )
    row_indices = torch.nonzero(eligible, as_tuple=False).flatten()
    count = int(row_indices.numel())
    if condition_id in _SEMANTIC_CONFLICT_CONDITIONS:
        return BidirectionalRetrievalResult(
            condition_id=condition_id,
            status=AlignmentStatus.NOT_APPLICABLE_SEMANTIC_CONFLICT,
            candidate_count=count,
            image_to_text=None,
            text_to_image=None,
        )
    if count == 0:
        return BidirectionalRetrievalResult(
            condition_id=condition_id,
            status=AlignmentStatus.UNDEFINED_EMPTY,
            candidate_count=0,
            image_to_text=None,
            text_to_image=None,
        )

    ids = tuple(sample_ids[index] for index in row_indices.tolist())
    image = image_representations.index_select(0, row_indices)
    text = text_representations.index_select(0, row_indices)
    _require_nonzero_rows("image_representations", image)
    _require_nonzero_rows("text_representations", text)
    return BidirectionalRetrievalResult(
        condition_id=condition_id,
        status=AlignmentStatus.DEFINED,
        candidate_count=count,
        image_to_text=_directional_retrieval(
            image, text, sample_ids=ids, chunk_size=chunk_size
        ),
        text_to_image=_directional_retrieval(
            text, image, sample_ids=ids, chunk_size=chunk_size
        ),
    )


def build_cka_membership(
    eligible_sample_ids: Sequence[str],
    *,
    dataset_id: str,
    split_manifest_sha256: str,
) -> CKAMembership:
    """Freeze the canonical first-min(2000,N) CKA membership."""

    ids = _sample_ids(eligible_sample_ids, name="eligible_sample_ids")
    dataset = _require_nonempty(dataset_id, name="dataset_id")
    split = _require_sha256(
        split_manifest_sha256, name="split_manifest_sha256"
    )
    ordered = _identity_order(
        ids,
        protocol=CKA_PROTOCOL,
        dataset_id=dataset,
        split_manifest_sha256=split,
    )
    selected = ordered[:CKA_MAX_SAMPLES]
    selected_membership_sha256 = _sha256(list(selected))
    identity = _sha256(
        {
            "protocol": CKA_PROTOCOL,
            "dataset_id": dataset,
            "split_manifest_hash": split,
            "selected_membership_sha256": selected_membership_sha256,
        }
    )
    return CKAMembership(
        protocol=CKA_PROTOCOL,
        dataset_id=dataset,
        split_manifest_sha256=split,
        selected_sample_ids=selected,
        selected_membership_sha256=selected_membership_sha256,
        membership_identity_sha256=identity,
    )


def resolve_cka_membership(
    membership: CKAMembership,
    *,
    current_sample_ids: Sequence[str],
    availability_mask: Tensor,
) -> ResolvedCKAMembership:
    """Resolve frozen members without substituting excluded samples."""

    if not isinstance(membership, CKAMembership):
        raise TypeError("membership must be a CKAMembership")
    ids = _sample_ids(current_sample_ids, name="current_sample_ids")
    if not isinstance(availability_mask, Tensor):
        raise TypeError("availability_mask must be a torch.Tensor")
    if availability_mask.dtype is not torch.bool:
        raise TypeError("availability_mask must use torch.bool")
    if availability_mask.shape != (len(ids), 2):
        raise ValueError("availability_mask must have shape [samples, 2]")
    available = availability_mask.all(dim=1).detach().cpu().tolist()
    row_by_id = {sample_id: index for index, sample_id in enumerate(ids)}
    used: list[str] = []
    row_indices: list[int] = []
    excluded: list[str] = []
    for sample_id in membership.selected_sample_ids:
        index = row_by_id.get(sample_id)
        if index is None or not available[index]:
            excluded.append(sample_id)
        else:
            used.append(sample_id)
            row_indices.append(index)
    return ResolvedCKAMembership(
        used_sample_ids=tuple(used),
        row_indices=tuple(row_indices),
        excluded_sample_ids=tuple(excluded),
    )


def _undefined_cka(
    condition_id: str,
    status: AlignmentStatus,
    membership: CKAMembership,
    *,
    resolved: ResolvedCKAMembership | None = None,
) -> LinearCKAResult:
    return LinearCKAResult(
        condition_id=condition_id,
        status=status,
        value=None,
        membership_identity_sha256=membership.membership_identity_sha256,
        selected_count=len(membership.selected_sample_ids),
        used_sample_ids=() if resolved is None else resolved.used_sample_ids,
        excluded_sample_ids=(
            membership.selected_sample_ids
            if resolved is None
            else resolved.excluded_sample_ids
        ),
    )


def compute_linear_cka(
    image_representations: Tensor,
    text_representations: Tensor,
    *,
    image_sample_ids: Sequence[str],
    text_sample_ids: Sequence[str],
    availability_mask: Tensor,
    membership: CKAMembership,
    condition_id: str,
) -> LinearCKAResult:
    """Compute centred feature-space linear CKA on frozen membership."""

    sample_ids, _ = _validate_inputs(
        image_representations,
        text_representations,
        image_sample_ids=image_sample_ids,
        text_sample_ids=text_sample_ids,
        availability_mask=availability_mask,
        condition_id=condition_id,
    )
    if not isinstance(membership, CKAMembership):
        raise TypeError("membership must be a CKAMembership")
    if condition_id in _MISSING_CONDITIONS:
        return _undefined_cka(
            condition_id,
            AlignmentStatus.UNDEFINED_MISSING_MODALITY,
            membership,
        )
    resolved = resolve_cka_membership(
        membership,
        current_sample_ids=sample_ids,
        availability_mask=availability_mask,
    )
    if not resolved.row_indices:
        return _undefined_cka(
            condition_id,
            AlignmentStatus.UNDEFINED_EMPTY,
            membership,
            resolved=resolved,
        )
    indices = torch.tensor(
        resolved.row_indices,
        dtype=torch.int64,
        device=image_representations.device,
    )
    image = image_representations.index_select(0, indices).to(torch.float64)
    text = text_representations.index_select(0, indices).to(torch.float64)
    image_centered = image - image.mean(dim=0, keepdim=True)
    text_centered = text - text.mean(dim=0, keepdim=True)
    cross = image_centered.transpose(0, 1) @ text_centered
    image_self = image_centered.transpose(0, 1) @ image_centered
    text_self = text_centered.transpose(0, 1) @ text_centered
    denominator = torch.linalg.matrix_norm(
        image_self, ord="fro"
    ) * torch.linalg.matrix_norm(text_self, ord="fro")
    if denominator.item() == 0.0:
        return _undefined_cka(
            condition_id,
            AlignmentStatus.UNDEFINED_DEGENERATE,
            membership,
            resolved=resolved,
        )
    numerator = torch.linalg.matrix_norm(cross, ord="fro").square()
    value = float((numerator / denominator).item())
    if not torch.isfinite(torch.tensor(value)).item():
        raise ValueError("linear CKA must be finite for non-degenerate inputs")
    return LinearCKAResult(
        condition_id=condition_id,
        status=AlignmentStatus.DEFINED,
        value=value,
        membership_identity_sha256=membership.membership_identity_sha256,
        selected_count=len(membership.selected_sample_ids),
        used_sample_ids=resolved.used_sample_ids,
        excluded_sample_ids=resolved.excluded_sample_ids,
    )


__all__ = [
    "CKA_MAX_SAMPLES",
    "CKA_PROTOCOL",
    "PROJECTION_DIMENSION",
    "SHUFFLE_PROTOCOL",
    "AlignmentStatus",
    "BidirectionalRetrievalResult",
    "CKAMembership",
    "CosineGapResult",
    "LinearCKAResult",
    "ResolvedCKAMembership",
    "RetrievalDirectionResult",
    "ShuffleReference",
    "build_cka_membership",
    "build_shuffle_reference",
    "compute_bidirectional_retrieval",
    "compute_cosine_gap",
    "compute_linear_cka",
    "resolve_cka_membership",
]
