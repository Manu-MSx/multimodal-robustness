"""Build Packet 031 immutable corruption instruction manifests.

No corruption or embedding is materialized.  Dataset adapters validate the
frozen processed populations, while this script supplies only frozen duplicate
evidence and delegates manifest semantics to ``corruption_manifest``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import socket
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Iterable

from robust_mm.data.conflict import ConflictSource
from robust_mm.data.corruption_manifest import (
    DEFAULT_GLOBAL_CORRUPTION_SEED,
    DatasetManifestIdentity,
    ManifestWriteResult,
    build_condition_manifest,
    corruption_manifest_filename,
    get_condition_definitions,
    write_condition_manifest,
)
from robust_mm.data.fashion import (
    CANONICAL_FASHION_SPLIT_IDENTITY,
    FashionDataset,
)
from robust_mm.data.mmimdb import (
    CANONICAL_MMIMDB_SPLIT_IDENTITY,
    MMIMDbDataset,
)
from robust_mm.data.n24news import CANONICAL_N24NEWS_IDENTITY, N24NewsDataset


_DATASET_ORDER = ("fashion", "mmimdb", "n24news")
_SPLIT_ORDER = ("train", "validation", "test")
_PUBLICATION_LOCK_STALE_SECONDS = 300.0


def _read_json(path: Path) -> dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return payload


def _canonical_json_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _process_is_alive(pid: object) -> bool:
    if type(pid) is not int or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _recover_stale_publication_lock(lock_path: Path) -> bool:
    try:
        age_seconds = time.time() - lock_path.stat().st_mtime
    except FileNotFoundError:
        return True
    if age_seconds < _PUBLICATION_LOCK_STALE_SECONDS:
        return False
    try:
        owner = json.loads(lock_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        owner = None
    if isinstance(owner, dict):
        if owner.get("hostname") == socket.gethostname() and _process_is_alive(
            owner.get("pid")
        ):
            return False
    try:
        lock_path.unlink()
    except FileNotFoundError:
        pass
    return True


def _write_immutable_json(path: Path, value: object) -> tuple[str, bool]:
    payload = _canonical_json_bytes(value) + b"\n"
    expected = hashlib.sha256(payload).hexdigest()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.is_file() and _file_sha256(path) == expected:
            return expected, False
        raise FileExistsError(f"immutable index already differs: {path}")
    temporary: Path | None = None
    lock_path = path.with_name(f".{path.name}.publication.lock")
    lock_fd: int | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", prefix=f".{path.name}.", suffix=".tmp", dir=path.parent, delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        for attempt in range(500):
            try:
                lock_fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                lock_record = _canonical_json_bytes(
                    {
                        "hostname": socket.gethostname(),
                        "pid": os.getpid(),
                        "protocol": "immutable-publication-lock-v1",
                    }
                )
                os.write(lock_fd, lock_record)
                os.fsync(lock_fd)
                break
            except FileExistsError:
                if path.is_file():
                    if _file_sha256(path) == expected:
                        return expected, False
                    raise FileExistsError(
                        f"immutable index was concurrently created differently: {path}"
                    )
                if _recover_stale_publication_lock(lock_path):
                    continue
                if attempt == 499:
                    raise FileExistsError(
                        f"immutable index publication lock is busy: {lock_path}"
                    )
                time.sleep(0.01)
        if path.exists():
            if path.is_file() and _file_sha256(path) == expected:
                return expected, False
            raise FileExistsError(
                f"immutable index was concurrently created differently: {path}"
            )
        os.replace(temporary, path)
        return expected, True
    finally:
        if lock_fd is not None:
            os.close(lock_fd)
            lock_path.unlink(missing_ok=True)
        if temporary is not None and temporary.exists():
            temporary.unlink()


class _UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, value: str) -> str:
        self.parent.setdefault(value, value)
        parent = self.parent[value]
        if parent != value:
            self.parent[value] = self.find(parent)
        return self.parent[value]

    def union_group(self, members: Iterable[str]) -> None:
        ordered = tuple(members)
        if len(ordered) < 2:
            return
        root = self.find(ordered[0])
        for member in ordered[1:]:
            other = self.find(member)
            if root != other:
                self.parent[other] = root

    def component_map(self) -> dict[str, str]:
        groups: dict[str, list[str]] = {}
        for member in self.parent:
            groups.setdefault(self.find(member), []).append(member)
        result: dict[str, str] = {}
        for members in groups.values():
            ordered = sorted(members)
            identity = hashlib.sha256(_canonical_json_bytes(ordered)).hexdigest()
            for member in ordered:
                result[member] = identity
        return result


def _fashion_duplicate_maps(project_root: Path) -> tuple[dict[str, str], dict[str, str]]:
    metadata = _read_json(
        project_root / "manifests" / "splits" / "fashion_split_metadata.json"
    )
    policy = metadata.get("duplicate_content_policy")
    if not isinstance(policy, dict) or policy.get("atomicity_verified") is not True:
        raise ValueError("Fashion duplicate-content evidence is not frozen/verified")
    image: dict[str, str] = {}
    for group in policy.get("cross_label_groups", []):
        if not isinstance(group, dict):
            raise ValueError("Fashion duplicate group is malformed")
        component = str(group["sha256"])
        for sample_id in group["sample_ids"]:
            image[str(sample_id)] = component
    # Same-class image groups are already excluded by the different-class rule;
    # no frozen cross-class exact-text component evidence exists for Fashion.
    return image, {}


def _mmimdb_duplicate_maps(project_root: Path) -> tuple[dict[str, str], dict[str, str]]:
    summary = _read_json(
        project_root / "results" / "data_audit" / "mmimdb_raw_summary.json"
    )
    facts = summary.get("observed_raw_facts")
    if not isinstance(facts, dict):
        raise ValueError("MM-IMDb observed raw facts are missing")
    posters = facts.get("poster_integrity")
    if not isinstance(posters, dict):
        raise ValueError("MM-IMDb poster integrity evidence is missing")
    image: dict[str, str] = {}
    for group in posters.get("exact_duplicate_groups", []):
        if not isinstance(group, dict):
            raise ValueError("MM-IMDb exact poster group is malformed")
        component = str(group["sha256"])
        for sample_id in group["sample_ids"]:
            image[str(sample_id)] = component
    return image, {}


def _n24news_duplicate_maps(project_root: Path) -> tuple[dict[str, str], dict[str, str]]:
    path = (
        project_root
        / "tables"
        / "data_audit"
        / "n24news_duplicate_groups.csv"
    )
    image_union = _UnionFind()
    text_union = _UnionFind()
    with path.open("r", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            duplicate_type = row["duplicate_type"]
            if duplicate_type not in {
                "image_bytes_exact",
                "raw_abstract_exact",
                "normalized_abstract_exact",
            }:
                continue
            members = json.loads(row["member_article_ids_json"])
            if not isinstance(members, list) or any(
                not isinstance(member, str) for member in members
            ):
                raise ValueError("N24News duplicate membership is malformed")
            if duplicate_type == "image_bytes_exact":
                image_union.union_group(members)
            else:
                text_union.union_group(members)
    return image_union.component_map(), text_union.component_map()


def _identity(dataset_id: str) -> DatasetManifestIdentity:
    if dataset_id == "fashion":
        digest = CANONICAL_FASHION_SPLIT_IDENTITY.manifest_sha256
        return DatasetManifestIdentity(dataset_id, digest, digest)
    if dataset_id == "mmimdb":
        digest = CANONICAL_MMIMDB_SPLIT_IDENTITY.manifest_sha256
        return DatasetManifestIdentity(dataset_id, digest, digest)
    return DatasetManifestIdentity(
        dataset_id,
        CANONICAL_N24NEWS_IDENTITY.population_identity_sha256,
        CANONICAL_N24NEWS_IDENTITY.project_split_identity_sha256,
    )


def _dataset_sources(
    project_root: Path, dataset_id: str
) -> dict[str, tuple[ConflictSource, ...]]:
    if dataset_id == "fashion":
        dataset = FashionDataset(project_root)
        image_components, text_components = _fashion_duplicate_maps(project_root)
    elif dataset_id == "mmimdb":
        dataset = MMIMDbDataset(project_root)
        image_components, text_components = _mmimdb_duplicate_maps(project_root)
    else:
        dataset = N24NewsDataset(project_root)
        image_components, text_components = _n24news_duplicate_maps(project_root)
    by_split: dict[str, list[ConflictSource]] = {split: [] for split in _SPLIT_ORDER}
    for index in range(len(dataset)):
        sample = dataset[index]
        provenance = sample.provenance
        if provenance is None or provenance.get("split") not in by_split:
            raise ValueError(f"{dataset_id} sample has no frozen project split")
        split = str(provenance["split"])
        by_split[split].append(
            ConflictSource(
                sample=sample,
                base_split=split,
                image_duplicate_component=image_components.get(sample.sample_id),
                text_duplicate_component=text_components.get(sample.sample_id),
            )
        )
    return {split: tuple(values) for split, values in by_split.items()}


def _build_and_write(
    sources: tuple[ConflictSource, ...],
    identity: DatasetManifestIdentity,
    condition_id: str,
    global_seed: int,
    output_root: Path,
) -> dict[str, object]:
    role = "training" if sources[0].base_split == "train" else "evaluation"
    conditions = {
        item.condition_id: item for item in get_condition_definitions(role)
    }
    manifest = build_condition_manifest(
        sources=sources,
        identity=identity,
        condition=conditions[condition_id],
        global_seed=global_seed,
    )
    path = output_root / identity.dataset_id / corruption_manifest_filename(manifest)
    result = write_condition_manifest(manifest, path)
    return _index_record(manifest, result, output_root)


def _index_record(
    manifest: dict[str, object], result: ManifestWriteResult, output_root: Path
) -> dict[str, object]:
    condition = manifest["condition"]
    assert isinstance(condition, dict)
    return {
        "relative_path": result.path.relative_to(output_root).as_posix(),
        "dataset": manifest["dataset"],
        "base_split": manifest["base_split"],
        "condition": condition["condition_id"],
        "row_count": manifest["row_count"],
        "corruption_fingerprint_sha256": result.corruption_fingerprint_sha256,
        "file_sha256": result.file_sha256,
        "created": result.created,
    }


def build_all(
    *,
    project_root: Path,
    datasets: tuple[str, ...],
    global_seed: int,
    workers: int,
) -> dict[str, object]:
    if datasets != _DATASET_ORDER:
        raise ValueError(
            "canonical corruption manifests require all three datasets exactly "
            "once in canonical order"
        )
    output_root = project_root / "manifests" / "corruption_manifests"
    index_records: list[dict[str, object]] = []
    for dataset_id in datasets:
        print(f"[{dataset_id}] validating frozen adapter and loading sample references", flush=True)
        sources_by_split = _dataset_sources(project_root, dataset_id)
        identity = _identity(dataset_id)
        conflict_tasks: list[
            tuple[tuple[ConflictSource, ...], DatasetManifestIdentity, str, int, Path]
        ] = []
        for split in _SPLIT_ORDER:
            sources = sources_by_split[split]
            role = "training" if split == "train" else "evaluation"
            for condition in get_condition_definitions(role):
                if condition.corruption_type == "semantic_conflict":
                    conflict_tasks.append(
                        (sources, identity, condition.condition_id, global_seed, output_root)
                    )
                    continue
                index_records.append(
                    _build_and_write(
                        sources,
                        identity,
                        condition.condition_id,
                        global_seed,
                        output_root,
                    )
                )
        print(
            f"[{dataset_id}] non-conflict manifests complete; "
            f"building {len(conflict_tasks)} donor mappings",
            flush=True,
        )
        with ProcessPoolExecutor(max_workers=min(workers, len(conflict_tasks))) as pool:
            futures = {
                pool.submit(_build_and_write, *task): task[2]
                for task in conflict_tasks
            }
            for future in as_completed(futures):
                record = future.result()
                index_records.append(record)
                print(
                    f"[{dataset_id}] {record['base_split']} {record['condition']} complete",
                    flush=True,
                )

    dataset_rank = {name: index for index, name in enumerate(_DATASET_ORDER)}
    split_rank = {name: index for index, name in enumerate(_SPLIT_ORDER)}
    condition_rank = {
        name.condition_id: index
        for index, name in enumerate(get_condition_definitions("evaluation"))
    }
    index_records.sort(
        key=lambda item: (
            dataset_rank[str(item["dataset"])],
            split_rank[str(item["base_split"])],
            condition_rank[str(item["condition"])],
        )
    )
    index = {
        "schema": {"name": "corruption_manifest_index", "version": 1},
        "protocol": {"id": "corruption-manifest-v1", "version": "1.0.0"},
        "global_corruption_seed": global_seed,
        "datasets": list(datasets),
        "manifest_count": len(index_records),
        "total_condition_rows": sum(int(item["row_count"]) for item in index_records),
        "manifest_order": "dataset, split, frozen condition order",
        "manifests": [
            {key: value for key, value in record.items() if key != "created"}
            for record in index_records
        ],
    }
    index_path = output_root / f"index__seed-{global_seed}.json"
    index_sha256, index_created = _write_immutable_json(index_path, index)
    return {
        "index_path": index_path,
        "index_sha256": index_sha256,
        "index_created": index_created,
        "manifest_count": len(index_records),
        "created_manifest_count": sum(bool(item["created"]) for item in index_records),
        "total_condition_rows": index["total_condition_rows"],
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--global-seed", type=int, default=DEFAULT_GLOBAL_CORRUPTION_SEED)
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=_DATASET_ORDER,
        default=list(_DATASET_ORDER),
    )
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if args.workers < 1:
        raise ValueError("--workers must be positive")
    project_root = args.project_root.expanduser().resolve()
    result = build_all(
        project_root=project_root,
        datasets=tuple(args.datasets),
        global_seed=args.global_seed,
        workers=args.workers,
    )
    print(json.dumps({key: str(value) if isinstance(value, Path) else value for key, value in result.items()}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
