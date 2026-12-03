"""Per-observation seed derivation for frozen perturbations."""
import hashlib
import json

CORRUPTION_SEED_PROTOCOL = "corruption-seed-v1"


DEFAULT_GLOBAL_CORRUPTION_SEED = 42


_MAX_SEED = (1 << 63) - 1


def _canonical_json_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def _require_nonempty_string(field_name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value


def _require_seed(field_name: str, value: object) -> int:
    if type(value) is not int or not 0 <= value <= _MAX_SEED:
        raise ValueError(
            f"{field_name} must be a non-negative non-boolean integer <= {_MAX_SEED}"
        )
    return value


def derive_corruption_seed(
    *,
    sample_id: str,
    corruption_family: str,
    severity: str,
    global_seed: int,
) -> int:
    """Derive one portable PCG64-compatible seed from scientific controls.

    The first 64 digest bits are interpreted as an unsigned big-endian integer
    and the high bit is cleared, yielding the existing corruption APIs' signed
    63-bit seed domain.
    """

    _require_nonempty_string("sample_id", sample_id)
    _require_nonempty_string("corruption_family", corruption_family)
    _require_nonempty_string("severity", severity)
    _require_seed("global_seed", global_seed)
    payload = {
        "protocol": CORRUPTION_SEED_PROTOCOL,
        "sample_id": sample_id,
        "corruption_family": corruption_family,
        "severity": severity,
        "global_seed": global_seed,
    }
    digest = hashlib.sha256(_canonical_json_bytes(payload)).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False) & _MAX_SEED
