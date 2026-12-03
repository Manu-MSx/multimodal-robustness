"""Validate complete final-analysis rosters against the frozen experiment matrix."""
from collections.abc import Sequence

FINAL_SEEDS = (101, 211, 307, 401, 503)


def validate_final_seed_order(seeds: Sequence[int]) -> None:
    """Reject missing, substituted or reordered fitting seeds before paired analysis."""
    if any(type(seed) is not int for seed in seeds) or tuple(seeds) != FINAL_SEEDS:
        raise ValueError(f"Expected ordered final fitting seeds {FINAL_SEEDS}")

