"""Create canonical Packet 020 Fashion metadata from the frozen split."""

from __future__ import annotations

import argparse
from pathlib import Path

from robust_mm.data.fashion import prepare_fashion


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare deterministic Fashion metadata and verify the full immutable "
            "raw inventory before and after publication."
        )
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=None,
        help="Optional repository/Drive root; otherwise use centralized resolution.",
    )
    return parser


def main() -> None:
    args = _parser().parse_args()
    result = prepare_fashion(args.project_root)
    print(f"metadata={result.metadata_path}")
    print(f"label_map={result.label_map_path}")
    print(f"sample_count={result.sample_count}")
    print(f"split_counts={dict(result.split_counts)}")
    print(f"changed_text_count={result.changed_text_count}")
    print(f"split_manifest_sha256={result.split_manifest_sha256}")
    print(f"raw_inventory_before={result.raw_inventory_sha256_before}")
    print(f"raw_inventory_after={result.raw_inventory_sha256_after}")
    print(
        "raw_inventory_unchanged="
        f"{result.raw_inventory_sha256_before == result.raw_inventory_sha256_after}"
    )


if __name__ == "__main__":
    main()
