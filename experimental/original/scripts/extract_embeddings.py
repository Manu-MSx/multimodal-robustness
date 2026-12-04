"""Run one Packet 035 resumable extraction condition.

Packet 036 owns full Colab orchestration.  This command is intentionally one
dataset, split and condition at a time so an interrupted invocation can simply
be repeated against the same Packet 016 cache manifests.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import torch

from robust_mm.config.paths import resolve_paths
from robust_mm.data.corruption_manifest import validate_condition_manifest
from robust_mm.data.fashion import FashionDataset
from robust_mm.data.mmimdb import MMIMDbDataset
from robust_mm.data.n24news import N24NewsDataset
from robust_mm.encoders.extract import (
    DEFAULT_EXTRACTION_SHARD_SIZE,
    extract_multimodal_embeddings,
)
from robust_mm.encoders.image_encoder import FrozenResNet50Encoder
from robust_mm.encoders.text_encoder import FrozenDistilBertEncoder


def _read_manifest(path: Path) -> dict[str, object]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    validate_condition_manifest(value)
    return value


def _condition_id(manifest: dict[str, object]) -> str:
    condition = manifest.get("condition")
    if not isinstance(condition, dict):
        raise ValueError("condition manifest has no condition object")
    condition_id = condition.get("condition_id")
    if not isinstance(condition_id, str):
        raise ValueError("condition manifest has no condition_id")
    return condition_id


def _load_supporting_manifests(
    directory: Path, *, dataset: str, split: str
) -> dict[str, dict[str, object]]:
    result: dict[str, dict[str, object]] = {}
    pattern = f"{dataset}__{split}__*.json"
    for path in sorted(directory.glob(pattern), key=lambda item: item.name):
        manifest = _read_manifest(path)
        condition_id = _condition_id(manifest)
        if condition_id in result:
            raise ValueError(
                f"multiple manifests found for condition {condition_id!r}"
            )
        result[condition_id] = manifest
    if not result:
        raise FileNotFoundError(
            f"no condition manifests matched {pattern!r} beneath {directory}"
        )
    return result


def _dataset(dataset: str, project_root: Path, split: str):
    constructors = {
        "fashion": FashionDataset,
        "mmimdb": MMIMDbDataset,
        "n24news": N24NewsDataset,
    }
    return constructors[dataset](project_root, split=split)


def _device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return device


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Resume one frozen multimodal embedding-extraction condition."
    )
    parser.add_argument("--project-root", type=Path, default=None)
    parser.add_argument("--dataset", choices=("fashion", "mmimdb", "n24news"), required=True)
    parser.add_argument("--split", choices=("train", "validation", "test"), required=True)
    parser.add_argument("--condition-manifest", type=Path, required=True)
    parser.add_argument(
        "--manifest-directory",
        type=Path,
        default=None,
        help="Defaults to the target condition manifest's parent directory.",
    )
    parser.add_argument("--shard-size", type=int, default=DEFAULT_EXTRACTION_SHARD_SIZE)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Operational encoder minibatch size; excluded from cache identity.",
    )
    parser.add_argument("--dtype", choices=("float16", "float32", "float64", "bfloat16"), default="float32")
    parser.add_argument("--device", default="auto")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    paths = resolve_paths(args.project_root)
    target_path = args.condition_manifest.expanduser().resolve()
    target = _read_manifest(target_path)
    if target.get("dataset") != args.dataset or target.get("base_split") != args.split:
        raise ValueError("CLI dataset/split differs from the target condition manifest")
    manifest_directory = (
        args.manifest_directory.expanduser().resolve()
        if args.manifest_directory is not None
        else target_path.parent
    )
    supporting = _load_supporting_manifests(
        manifest_directory, dataset=args.dataset, split=args.split
    )
    supporting[_condition_id(target)] = target
    samples = _dataset(args.dataset, paths.project_root, args.split)
    device = _device(args.device)
    image_encoder = FrozenResNet50Encoder().to(device)
    text_encoder = FrozenDistilBertEncoder().to(device)
    result = extract_multimodal_embeddings(
        paths=paths,
        samples=samples,
        condition_manifest=target,
        supporting_manifests=supporting,
        image_encoder=image_encoder,
        text_encoder=text_encoder,
        shard_size=args.shard_size,
        batch_size=args.batch_size,
        dtype=args.dtype,
    )
    print(
        json.dumps(
            {
                "status": "complete",
                "dataset": result.dataset,
                "split": result.split,
                "condition_id": result.condition_id,
                "condition_fingerprint": result.condition_fingerprint,
                "image_cache_key": result.image_cache.key.digest,
                "text_cache_key": result.text_cache.key.digest,
                "provenance_path": str(result.provenance_path),
                "device": str(device),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
