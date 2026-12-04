"""Create or validate canonical D3-008 N24News processed metadata."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from robust_mm.data.n24news import (
    CANONICAL_N24NEWS_IDENTITY,
    N24NewsFrozenIdentity,
    prepare_n24news,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare deterministic N24News raw-reference metadata without "
            "tokenization, image rewriting, or shared registry changes."
        )
    )
    parser.add_argument("--project-root", type=Path, default=None)
    parser.add_argument(
        "--validation-only",
        action="store_true",
        help="Build and validate in memory without writing canonical outputs.",
    )
    parser.add_argument(
        "--identity-json",
        type=Path,
        default=None,
        help="Test-only/fixture identity override; canonical execution omits it.",
    )
    return parser


def _load_identity(path: Path | None) -> N24NewsFrozenIdentity:
    if path is None:
        return CANONICAL_N24NEWS_IDENTITY
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("identity override must be a JSON object")
    return N24NewsFrozenIdentity(**value)


def main() -> None:
    args = _parser().parse_args()
    result = prepare_n24news(
        args.project_root,
        expected_identity=_load_identity(args.identity_json),
        publish=not args.validation_only,
    )
    print(f"metadata={result.metadata_path}")
    print(f"label_map={result.label_map_path}")
    print(f"summary={result.summary_path}")
    print(f"sample_count={result.sample_count}")
    print(f"split_counts={dict(result.split_counts)}")
    print(f"changed_text_count={result.changed_text_count}")
    print(f"logical_rows_sha256={result.logical_rows_sha256}")
    print(f"processed_protocol_sha256={result.processed_protocol_sha256}")
    print(f"published={result.published}")
    print(f"reused_existing={result.reused_existing}")


if __name__ == "__main__":
    main()
