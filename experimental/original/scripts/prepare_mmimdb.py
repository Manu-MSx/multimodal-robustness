"""Create canonical Packet 024 MM-IMDb metadata from the frozen split."""

from __future__ import annotations

import argparse
from pathlib import Path

from robust_mm.data.mmimdb import prepare_mmimdb


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare deterministic MM-IMDb raw-reference metadata and verify the "
            "complete immutable raw inventory before publication."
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
    result = prepare_mmimdb(args.project_root)
    print(f"metadata={result.metadata_path}")
    print(f"label_map={result.label_map_path}")
    print(f"sample_count={result.sample_count}")
    print(f"split_counts={dict(result.split_counts)}")
    print(f"changed_text_count={result.changed_text_count}")
    print(f"selected_empty_text_count={result.selected_empty_text_count}")
    print(f"logical_rows_sha256={result.logical_rows_sha256}")
    print(f"split_manifest_sha256={result.split_manifest_sha256}")
    print(f"raw_inventory_trusted={result.raw_inventory_trusted_sha256}")
    print(f"raw_inventory_verified={result.raw_inventory_verified_sha256}")
    print(
        "raw_inventory_unchanged="
        f"{result.raw_inventory_trusted_sha256 == result.raw_inventory_verified_sha256}"
    )


if __name__ == "__main__":
    main()
