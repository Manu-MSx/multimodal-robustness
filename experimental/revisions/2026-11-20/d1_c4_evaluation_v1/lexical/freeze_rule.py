"""Verify the manager-bound preflight and exclusively create the C4 rule lock."""

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
PREFLIGHT = HERE.parents[1] / "d1_c4_preflight"
ACCEPTED = "8a88dafb6ba9c2f2782ecf97313c8b93c4193f3ee5eb43863f83da9f608a7da5"
LOCK = HERE / "rule_freeze.json"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def json_read(path):
    return json.loads(path.read_bytes())


def freeze():
    manifest = PREFLIGHT / "artifact_manifest.json"
    require(digest(manifest) == ACCEPTED, "Preflight manifest digest mismatch")
    for entry in json_read(manifest)["entries"]:
        path = PREFLIGHT / entry["path"]
        require(path.stat().st_size == entry["bytes"] and digest(path) == entry["sha256"], str(path))
    path = PREFLIGHT / "coverage_and_text_scope.json"
    scope = json_read(path)
    source = scope["source_data"]
    dictionary = ROOT / source["processed"]["label_map_relative_path"]
    require(digest(dictionary) == source["processed"]["label_map_file_sha256"], "Dictionary mismatch")
    lock = {
        "preflight_manifest_sha256": ACCEPTED, "scope_sha256": digest(path),
        "accepted_rule": scope["proposed_text_rule"], "data_contract": source,
        "canonical_labels_in_index_order": json_read(dictionary)["labels"],
        "implementation_conventions": {
            "eligible": "Every bound split record, including available empty descriptions. Nonempty means nonzero length after frozen whitespace normalization.",
            "supplementary": "Canonical phrases plus exactly the listed aliases. Per flag, alias-only means true under the augmented dictionary and false under canonical matching at the same visibility.",
            "visibility_loss": "Per dictionary and flag, true on the full description and false inside the retained tokenizer window. Also tabulate reverse changes and gains/losses for derived flags.",
            "offsets": "Zero-based half-open Unicode character offsets in processed text. Map each casefold expansion to its original character. Match full lexical tokens before filtering against retained offset window. Ignore padding and special offsets.",
            "examples": "Within the frozen hash order, show up to two per split and canonical full-text bucket. Pick earliest own match or earliest other match by (start, end, class index). Show up to 75 characters on each side or opening 150 characters for no match.",
            "zero_denominator": "CSV rate fields are blank for undefined fractions.",
        },
    }
    data = (json.dumps(lock, ensure_ascii=False, indent=2) + "\n").encode()
    if LOCK.exists():
        require(LOCK.read_bytes() == data, "Existing rule freeze differs")
    else:
        with LOCK.open("xb") as stream:
            stream.write(data)
    return lock


if __name__ == "__main__":
    freeze()
    print(digest(LOCK))
