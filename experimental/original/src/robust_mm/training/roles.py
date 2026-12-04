"""Deterministic, group-safe training-only fitting-role manifests.

The manifest partitions only an already-frozen outer-training population.  It
is scientific input shared by every experimental seed; the dedicated role
assignment seed is fixed at 42 and appears in the canonical identity.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from types import MappingProxyType
from typing import Literal
from uuid import uuid4


FITTING_ROLES = ("head_fit", "temperature_fit", "gate_fit")
ROLE_ASSIGNMENT_SEED = 42
_ROLE_SHARES = {
    "head_fit": Fraction(7, 10),
    "temperature_fit": Fraction(1, 10),
    "gate_fit": Fraction(2, 10),
}
_SCHEMA_NAME = "robust_mm.training_role_manifest"
_SCHEMA_VERSION = 1
_LEGACY_ALGORITHM = "deterministic_group_stratified_greedy_v1"
_ALGORITHM = "deterministic_count_primary_group_stratified_greedy_v2"
_SUPPORTED_ALGORITHMS = frozenset({_LEGACY_ALGORITHM, _ALGORITHM})
_SHA256 = re.compile(r"[0-9a-f]{64}")

TargetKind = Literal["multiclass", "multilabel"]


def _require_text(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


@dataclass(frozen=True, slots=True)
class RoleRecord:
    """One stable outer-split record supplied to role assignment."""

    sample_id: str
    outer_split: str
    target: int | tuple[int, ...]
    hard_group_id: str | None = None

    def __post_init__(self) -> None:
        _require_text("sample_id", self.sample_id)
        _require_text("outer_split", self.outer_split)
        if self.hard_group_id is not None:
            _require_text("hard_group_id", self.hard_group_id)


@dataclass(frozen=True, slots=True)
class RoleAssignment:
    sample_id: str
    role: str
    hard_group_id: str


@dataclass(frozen=True, slots=True)
class TrainingRoleManifest:
    """Canonical role assignment plus auditable allocation diagnostics."""

    dataset_id: str
    split_manifest_sha256: str
    target_kind: TargetKind
    label_count: int
    assignment_seed: int
    assignments: tuple[RoleAssignment, ...]
    role_counts_items: tuple[tuple[str, int], ...]
    role_label_counts_items: tuple[tuple[str, tuple[int, ...]], ...]
    target_count_items: tuple[tuple[str, int], ...]
    exact_target_counts_achieved: bool
    algorithm: str

    def __post_init__(self) -> None:
        _require_text("dataset_id", self.dataset_id)
        if _SHA256.fullmatch(self.split_manifest_sha256) is None:
            raise ValueError("split_manifest_sha256 must be a lowercase SHA-256")
        if self.target_kind not in {"multiclass", "multilabel"}:
            raise ValueError("target_kind must be multiclass or multilabel")
        if type(self.label_count) is not int or self.label_count < 1:
            raise ValueError("label_count must be a positive integer")
        if self.assignment_seed != ROLE_ASSIGNMENT_SEED:
            raise ValueError("assignment_seed must remain fixed at 42")
        if self.algorithm not in _SUPPORTED_ALGORITHMS:
            raise ValueError("unsupported role-assignment algorithm")
        if not self.assignments:
            raise ValueError("assignments must not be empty")
        sample_ids = [assignment.sample_id for assignment in self.assignments]
        if len(set(sample_ids)) != len(sample_ids):
            raise ValueError("assignments contain duplicate sample IDs")
        if any(assignment.role not in FITTING_ROLES for assignment in self.assignments):
            raise ValueError("assignment contains an unsupported fitting role")
        group_roles: dict[str, set[str]] = defaultdict(set)
        for assignment in self.assignments:
            group_roles[assignment.hard_group_id].add(assignment.role)
        if any(len(values) != 1 for values in group_roles.values()):
            raise ValueError("hard duplicate groups must remain atomic")
        if tuple(role for role, _ in self.role_counts_items) != FITTING_ROLES:
            raise ValueError("role counts must use the canonical role order")
        if tuple(role for role, _ in self.role_label_counts_items) != FITTING_ROLES:
            raise ValueError("role label counts must use the canonical role order")
        if tuple(role for role, _ in self.target_count_items) != FITTING_ROLES:
            raise ValueError("target counts must use the canonical role order")
        if sum(value for _, value in self.role_counts_items) != len(self.assignments):
            raise ValueError("role counts do not cover every assignment")
        if any(len(values) != self.label_count for _, values in self.role_label_counts_items):
            raise ValueError("role label counts have the wrong label dimension")

    @property
    def assignment_map(self) -> Mapping[str, str]:
        return MappingProxyType(
            {assignment.sample_id: assignment.role for assignment in self.assignments}
        )

    @property
    def role_counts(self) -> Mapping[str, int]:
        return MappingProxyType(dict(self.role_counts_items))

    @property
    def target_counts(self) -> Mapping[str, int]:
        return MappingProxyType(dict(self.target_count_items))

    @property
    def role_label_counts(self) -> Mapping[str, tuple[int, ...]]:
        return MappingProxyType(dict(self.role_label_counts_items))

    @property
    def role_label_coverage(self) -> Mapping[str, tuple[int, ...]]:
        return MappingProxyType(
            {
                role: tuple(index for index, count in enumerate(counts) if count > 0)
                for role, counts in self.role_label_counts_items
            }
        )

    @property
    def target_proportions(self) -> Mapping[str, float]:
        return MappingProxyType(
            {role: float(_ROLE_SHARES[role]) for role in FITTING_ROLES}
        )

    @property
    def observed_proportions(self) -> Mapping[str, float]:
        total = len(self.assignments)
        return MappingProxyType(
            {role: count / total for role, count in self.role_counts_items}
        )

    def to_payload(self) -> dict[str, object]:
        return {
            "schema": {"name": _SCHEMA_NAME, "version": _SCHEMA_VERSION},
            "protocol": {
                "algorithm": self.algorithm,
                "assignment_seed": self.assignment_seed,
                "experimental_seed_independent": True,
                "roles": list(FITTING_ROLES),
                "target_proportions": dict(self.target_proportions),
                "hard_groups_atomic": True,
                "canonical_tie_break": "sha256_canonical_json",
            },
            "dataset_id": self.dataset_id,
            "split_manifest_sha256": self.split_manifest_sha256,
            "outer_source_split": "train",
            "target_kind": self.target_kind,
            "label_count": self.label_count,
            "assignments": [
                {
                    "sample_id": assignment.sample_id,
                    "role": assignment.role,
                    "hard_group_id": assignment.hard_group_id,
                }
                for assignment in self.assignments
            ],
            "summary": {
                "total_records": len(self.assignments),
                "role_counts": dict(self.role_counts),
                "target_counts": dict(self.target_counts),
                "observed_proportions": dict(self.observed_proportions),
                "role_label_counts": {
                    role: list(counts)
                    for role, counts in self.role_label_counts_items
                },
                "role_label_coverage": {
                    role: list(indices)
                    for role, indices in self.role_label_coverage.items()
                },
                "exact_target_counts_achieved": self.exact_target_counts_achieved,
            },
        }

    def canonical_bytes(self) -> bytes:
        return (
            json.dumps(
                self.to_payload(),
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=True,
                allow_nan=False,
            )
            + "\n"
        ).encode("utf-8")

    @property
    def sha256(self) -> str:
        return sha256(self.canonical_bytes()).hexdigest()


def _target_vector(
    target: int | tuple[int, ...], *, target_kind: TargetKind, label_count: int
) -> tuple[int, ...]:
    if target_kind == "multiclass":
        if type(target) is not int or not 0 <= target < label_count:
            raise ValueError("multiclass targets must be integer class indices")
        values = [0] * label_count
        values[target] = 1
        return tuple(values)
    if not isinstance(target, tuple) or len(target) != label_count:
        raise ValueError("multilabel targets must be fixed-length binary tuples")
    if any(type(value) is not int or value not in (0, 1) for value in target):
        raise ValueError("multilabel targets must contain only integer 0/1 values")
    return target


def _apportioned_counts(total: int) -> dict[str, int]:
    floors = {role: int(_ROLE_SHARES[role] * total) for role in FITTING_ROLES}
    remaining = total - sum(floors.values())
    remainders = sorted(
        FITTING_ROLES,
        key=lambda role: (-(_ROLE_SHARES[role] * total - floors[role]), FITTING_ROLES.index(role)),
    )
    for role in remainders[:remaining]:
        floors[role] += 1
    return floors


def _canonical_group_key(
    *, dataset_id: str, split_manifest_sha256: str, group_id: str, sample_ids: Sequence[str]
) -> str:
    payload = {
        "assignment_seed": ROLE_ASSIGNMENT_SEED,
        "dataset_id": dataset_id,
        "group_id": group_id,
        "sample_ids": sorted(sample_ids),
        "split_manifest_sha256": split_manifest_sha256,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return sha256(canonical.encode("utf-8")).hexdigest()


def build_training_role_manifest(
    *,
    dataset_id: str,
    split_manifest_sha256: str,
    target_kind: TargetKind,
    label_count: int,
    records: Sequence[RoleRecord],
) -> TrainingRoleManifest:
    """Assign the supplied frozen outer-training records to fitting roles."""

    _require_text("dataset_id", dataset_id)
    if _SHA256.fullmatch(split_manifest_sha256) is None:
        raise ValueError("split_manifest_sha256 must be a lowercase SHA-256")
    if target_kind not in {"multiclass", "multilabel"}:
        raise ValueError("target_kind must be multiclass or multilabel")
    if type(label_count) is not int or label_count < 1:
        raise ValueError("label_count must be a positive integer")
    if isinstance(records, (str, bytes)) or not records:
        raise ValueError("records must be a non-empty sequence")
    if any(not isinstance(record, RoleRecord) for record in records):
        raise TypeError("records must contain RoleRecord values")
    if any(record.outer_split != "train" for record in records):
        raise ValueError("role manifests may contain only frozen outer training records")
    sample_ids = [record.sample_id for record in records]
    if len(set(sample_ids)) != len(sample_ids):
        raise ValueError("records contain duplicate sample IDs")

    vectors = {
        record.sample_id: _target_vector(
            record.target, target_kind=target_kind, label_count=label_count
        )
        for record in records
    }
    grouped: dict[str, list[RoleRecord]] = defaultdict(list)
    for record in records:
        group_id = record.hard_group_id or f"singleton:{record.sample_id}"
        grouped[group_id].append(record)
    total_labels = [0] * label_count
    for vector in vectors.values():
        for index, value in enumerate(vector):
            total_labels[index] += value

    groups: list[tuple[Fraction, int, str, str, list[RoleRecord], tuple[int, ...]]] = []
    for group_id, members in grouped.items():
        label_counts = tuple(
            sum(vectors[member.sample_id][index] for member in members)
            for index in range(label_count)
        )
        rarity = sum(
            (
                Fraction(label_counts[index], total_labels[index])
                if total_labels[index]
                else Fraction(0)
            )
            for index in range(label_count)
        )
        tie_key = _canonical_group_key(
            dataset_id=dataset_id,
            split_manifest_sha256=split_manifest_sha256,
            group_id=group_id,
            sample_ids=[member.sample_id for member in members],
        )
        groups.append((rarity, len(members), tie_key, group_id, members, label_counts))
    # Place the inflexible non-singleton groups before singleton groups.  This
    # preserves atomic duplicate components while leaving unit groups available
    # to fill any exact apportioned capacity that remains.
    groups.sort(key=lambda item: (item[1] == 1, -item[1], -item[0], item[2]))

    target_counts = _apportioned_counts(len(records))
    role_counts = {role: 0 for role in FITTING_ROLES}
    role_labels = {role: [0] * label_count for role in FITTING_ROLES}
    assignments: list[RoleAssignment] = []

    def sample_count_error(candidate_role: str, group_size: int) -> int:
        return sum(
            abs(
                role_counts[role]
                + (group_size if role == candidate_role else 0)
                - target_counts[role]
            )
            for role in FITTING_ROLES
        )

    def label_allocation_delta(candidate_role: str, labels: tuple[int, ...]) -> float:
        """Return the normalized label-error change for one candidate role."""

        share = float(_ROLE_SHARES[candidate_role])
        score = 0.0
        active_labels = 0
        for index, total in enumerate(total_labels):
            if total == 0:
                continue
            active_labels += 1
            target = total * share
            scale = max(target, 1.0)
            current = role_labels[candidate_role][index]
            proposed = current + labels[index]
            score += ((proposed - target) / scale) ** 2
            score -= ((current - target) / scale) ** 2
        return score / active_labels if active_labels else 0.0

    for _, group_size, _, group_id, members, label_counts in groups:
        within_capacity = tuple(
            role
            for role in FITTING_ROLES
            if role_counts[role] + group_size <= target_counts[role]
        )
        candidates = within_capacity or FITTING_ROLES
        selected = min(
            candidates,
            key=lambda role: (
                sample_count_error(role, group_size),
                label_allocation_delta(role, label_counts),
                FITTING_ROLES.index(role),
            ),
        )
        role_counts[selected] += group_size
        for index, value in enumerate(label_counts):
            role_labels[selected][index] += value
        assignments.extend(
            RoleAssignment(member.sample_id, selected, group_id) for member in members
        )

    assignments.sort(key=lambda assignment: assignment.sample_id)
    return TrainingRoleManifest(
        dataset_id=dataset_id,
        split_manifest_sha256=split_manifest_sha256,
        target_kind=target_kind,
        label_count=label_count,
        assignment_seed=ROLE_ASSIGNMENT_SEED,
        assignments=tuple(assignments),
        role_counts_items=tuple((role, role_counts[role]) for role in FITTING_ROLES),
        role_label_counts_items=tuple(
            (role, tuple(role_labels[role])) for role in FITTING_ROLES
        ),
        target_count_items=tuple((role, target_counts[role]) for role in FITTING_ROLES),
        exact_target_counts_achieved=all(
            role_counts[role] == target_counts[role] for role in FITTING_ROLES
        ),
        algorithm=_ALGORITHM,
    )


def write_training_role_manifest(manifest: TrainingRoleManifest, path: Path | str) -> None:
    if not isinstance(manifest, TrainingRoleManifest):
        raise TypeError("manifest must be a TrainingRoleManifest")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as output:
            output.write(manifest.canonical_bytes())
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def load_training_role_manifest(
    path: Path | str, *, expected_sha256: str | None = None
) -> TrainingRoleManifest:
    source = Path(path)
    raw = source.read_bytes()
    observed_sha256 = sha256(raw).hexdigest()
    if expected_sha256 is not None and observed_sha256 != expected_sha256:
        raise ValueError(
            f"Role manifest SHA-256 mismatch: expected {expected_sha256}, found {observed_sha256}"
        )
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("Role manifest must be valid UTF-8 JSON") from error
    if payload.get("schema") != {"name": _SCHEMA_NAME, "version": _SCHEMA_VERSION}:
        raise ValueError("Unsupported role manifest schema")
    protocol = payload.get("protocol", {})
    summary = payload.get("summary", {})
    manifest = TrainingRoleManifest(
        dataset_id=payload["dataset_id"],
        split_manifest_sha256=payload["split_manifest_sha256"],
        target_kind=payload["target_kind"],
        label_count=payload["label_count"],
        assignment_seed=protocol["assignment_seed"],
        assignments=tuple(
            RoleAssignment(
                item["sample_id"], item["role"], item["hard_group_id"]
            )
            for item in payload["assignments"]
        ),
        role_counts_items=tuple(
            (role, summary["role_counts"][role]) for role in FITTING_ROLES
        ),
        role_label_counts_items=tuple(
            (role, tuple(summary["role_label_counts"][role]))
            for role in FITTING_ROLES
        ),
        target_count_items=tuple(
            (role, summary["target_counts"][role]) for role in FITTING_ROLES
        ),
        exact_target_counts_achieved=summary["exact_target_counts_achieved"],
        algorithm=protocol["algorithm"],
    )
    if raw != manifest.canonical_bytes():
        raise ValueError("Role manifest is not in canonical serialized form")
    return manifest


__all__ = [
    "FITTING_ROLES",
    "ROLE_ASSIGNMENT_SEED",
    "RoleAssignment",
    "RoleRecord",
    "TrainingRoleManifest",
    "build_training_role_manifest",
    "load_training_role_manifest",
    "write_training_role_manifest",
]
