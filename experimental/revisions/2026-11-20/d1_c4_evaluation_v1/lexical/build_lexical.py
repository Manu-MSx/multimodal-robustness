"""Run the frozen lexical audit offline. All outputs are create-or-verify."""

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from hashlib import sha256
import importlib.metadata
import io
import json
from pathlib import Path
import platform
import re
import unicodedata

from freeze_rule import HERE, LOCK, PREFLIGHT, ROOT, digest, freeze, json_read, require

DEFAULT_TOKENIZER = ROOT / ("transfer/local_fashion_text_caches/hf_cache/hub/"
    "models--distilbert--distilbert-base-uncased/snapshots/12040accade4e8a0f71eabdb258fecc2e7e948be")
SPLITS = ("train", "validation", "test")
DICT = ("canonical", "canonical_plus_aliases")
VIEWS = ("full", "visible")
FLAGS = ("own", "any", "other", "multiple_distinct")
SPACE = re.compile("[\u0009-\u000d\u0020\u0085\u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000]+")


def canonical(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def verified_records(lock, tokenizer_dir):
    import pyarrow.parquet as pq

    scope = json_read(PREFLIGHT / "coverage_and_text_scope.json")
    source = lock["data_contract"]
    proc = source["processed"]
    split_meta = next(x for x in scope["source_files"] if x["path"].endswith("fashion_split_metadata.json"))
    label_path = ROOT / proc["label_map_relative_path"]
    split_meta_path = ROOT / split_meta["path"]
    raw_path = ROOT / source["raw"]["relative_path"]
    parquet_path = ROOT / proc["metadata_relative_path"]
    mapping = json_read(label_path)
    split_binding = mapping["source_split_manifest"]
    split_path = ROOT / split_binding["relative_path"]
    bindings = {label_path: proc["label_map_file_sha256"], split_meta_path: split_meta["sha256"],
                raw_path: source["raw"]["sha256"], parquet_path: proc["metadata_file_sha256"],
                split_path: split_binding["sha256"]}
    for name, identity in source["tokenizer_assets"].items():
        asset = tokenizer_dir / name
        require(asset.stat().st_size == identity["size_bytes"], f"Asset size: {asset}")
        bindings[asset] = identity["sha256"]
    for path, expected in bindings.items():
        require(digest(path) == expected, f"Digest mismatch: {path}")
    frozen_map = json_read(split_meta_path)["label_mapping"]
    labels = lock["canonical_labels_in_index_order"]
    indices = {label: i for i, label in enumerate(labels)}
    require(len(indices) == len(labels) == proc["class_count"] == 142, "Class count")
    require(frozen_map["labels"] == mapping["labels"] == labels and
            frozen_map["label_to_index"] == mapping["label_to_index"] == indices and
            sha256(canonical(indices)).hexdigest() == proc["label_mapping_sha256"], "Class order")
    with split_path.open(encoding="utf-8", newline="") as stream:
        frozen = list(csv.DictReader(stream))
    ids = {row["sample_id"] for row in frozen}
    require(len(frozen) == len(ids) and "" not in ids, "Split ID uniqueness")
    with raw_path.open(encoding="utf-8-sig", newline="") as stream:
        raw = {}
        for row in csv.DictReader(stream):
            require(row["image"] not in raw, "Duplicate raw ID")
            raw[row["image"]] = (row["category"], row["description"])
    require(ids == raw.keys(), "Raw ID coverage")
    table = pq.read_table(parquet_path)
    metadata = table.schema.metadata
    require(metadata[b"robust_mm.schema"].decode() == proc["metadata_schema"] and
            metadata[b"robust_mm.logical_rows_sha256"].decode() == proc["logical_rows_sha256"],
            "Parquet logical identity")
    records = table.to_pylist()
    logical = sha256()
    for item, ref in zip(records, frozen, strict=True):
        logical.update(canonical(item) + b"\n")
        require(all(item[k] == v for k, v in ref.items()), "Frozen membership/order")
        category, description = raw[item["sample_id"]]
        clean = SPACE.sub(" ", description).strip(" ")
        changed = description != clean
        require(category == item["label"] and item["label_index"] == indices[category], "Raw target")
        require(clean == item["text"] and item["text_whitespace_changed"] == changed and
                item["text_original"] == (description if changed else None) and
                item["text_available"] is True, "Raw description provenance")
    require(logical.hexdigest() == proc["logical_rows_sha256"], "Logical records")
    require(Counter(r["split"] for r in records) == source["split_counts"], "Split counts")
    require({s: len({r["label"] for r in records if r["split"] == s}) for s in SPLITS}
            == source["represented_classes"], "Split class support")
    receipts = {str(p.relative_to(ROOT) if p.is_relative_to(ROOT) else p): h for p, h in bindings.items()}
    return records, receipts


def words(text):
    """Casefold alphanumeric runs while keeping offsets in the original Python string."""
    result, word = [], []
    start = end = 0
    for i, char in enumerate(text):
        for folded in char.casefold():
            if folded.isalnum():
                if not word:
                    start = i
                word.append(folded)
                end = i + 1
            elif word:
                result.append(("".join(word), start, end))
                word.clear()
    if word:
        result.append(("".join(word), start, end))
    return result


@dataclass(frozen=True, order=True)
class Hit:
    start: int
    end: int
    target: int
    kind: str
    phrase: str


def dictionary(labels, aliases):
    by_first = defaultdict(list)
    for i, label in enumerate(labels):
        for phrase in (label, *aliases.get(label, [])):
            seq = tuple(w for w, _, _ in words(phrase))
            by_first[seq[0]].append((seq, i, "canonical" if phrase == label else "alias", phrase))
    return by_first


def occurrences(tokens, dictionary_index):
    sequence = tuple(word for word, _, _ in tokens)
    result = []
    for i, (word, start, _) in enumerate(tokens):
        for phrase_words, target, kind, phrase in dictionary_index.get(word, ()):
            j = i + len(phrase_words)
            if sequence[i:j] == phrase_words:
                result.append(Hit(start, tokens[j - 1][2], target, kind, phrase))
    return sorted(result)


def window(encoding):
    spans = [(a, b) for (a, b), special, mask in zip(
        encoding.offsets, encoding.special_tokens_mask, encoding.attention_mask, strict=True
    ) if mask and not special and b > a]
    return (min(a for a, _ in spans), max(b for _, b in spans)) if spans else (0, 0)


def visible(hit, left, right):
    return left <= hit.start and hit.end <= right


def flags(hits, target):
    keys = {h.target for h in hits}
    return dict(zip(FLAGS, (target in keys, bool(keys), bool(keys - {target}), len(keys) > 1), strict=True))


def fraction(n, denominator):
    return n / denominator if denominator else None


def csv_string(rows):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def save(name, content):
    path = HERE / name
    data = content.encode()
    if path.exists():
        require(path.read_bytes() == data, f"Existing result differs: {name}")
    else:
        with path.open("xb") as stream:
            stream.write(data)


def example(row, canonical_hits, labels):
    own = [h for h in canonical_hits if h.target == row["label_index"]]
    bucket = "own_present" if own else ("other_only" if canonical_hits else "no_label")
    chosen = (own or canonical_hits or [None])[0]
    key = sha256((row["split"] + "\n" + row["sample_id"]).encode()).hexdigest()
    text = row["text"]
    lo = max(0, chosen.start - 75) if chosen else 0
    hi = min(len(text), chosen.end + 75 if chosen else 150)
    return dict(split=row["split"], bucket=bucket, order_sha256=key, sample_id=row["sample_id"],
                target=row["label"], matched_label=labels[chosen.target] if chosen else "",
                matched_term=text[chosen.start:chosen.end] if chosen else "",
                start=chosen.start if chosen else "", end=chosen.end if chosen else "",
                excerpt_start=lo, excerpt_end=hi, excerpt=text[lo:hi])


def run(tokenizer_dir):
    from tokenizers import Tokenizer

    lock = freeze()
    labels = lock["canonical_labels_in_index_order"]
    index = dictionary(labels, lock["accepted_rule"]["supplementary_aliases_by_canonical_label"])
    records, receipts = verified_records(lock, tokenizer_dir)
    tokenizer = Tokenizer.from_file(str(tokenizer_dir / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=512, direction="right", stride=0)
    tokenizer.enable_padding(direction="right", pad_id=0, pad_token="[PAD]")
    counts, totals, per_class, examples, trunc = Counter(), Counter(), Counter(), defaultdict(list), []
    for i in range(0, len(records), 128):
        chunk = records[i:i + 128]
        encodings = tokenizer.encode_batch([r["text"] for r in chunk], add_special_tokens=True)
        for row, enc in zip(chunk, encodings, strict=True):
            s, target, text = row["split"], row["label_index"], row["text"]
            left, right = window(enc)
            require(len(enc.ids) <= 512 and enc.ids[0] == 101 and
                    enc.ids[sum(enc.attention_mask)-1] == 102, "512-token encoding contract")
            truncated = bool(enc.overflowing)
            tokens = words(text)
            hits = occurrences(tokens, index)
            totals[s, "all"] += 1
            totals[s, "nonempty"] += bool(text)
            totals[s, "truncated"] += truncated
            per_class[s, target, "all"] += 1
            per_class[s, target, "nonempty"] += bool(text)
            f = {}
            for d in DICT:
                full = hits if d == DICT[1] else [h for h in hits if h.kind == "canonical"]
                for view in VIEWS:
                    subset = full if view == "full" else [h for h in full if visible(h, left, right)]
                    f[d, view] = flags(subset, target)
                    for flag, value in f[d, view].items():
                        counts[s, d, view, flag] += value
                    per_class[s, target, d, view] += f[d, view]["own"]
                if d == DICT[0]:
                    entry = example(row, full, labels)
                    bucket = examples[s, entry["bucket"]]
                    bucket.append(entry)
                    bucket.sort(key=lambda e: (e["order_sha256"], e["sample_id"]))
                    del bucket[2:]
                for flag in FLAGS:
                    a, b = f[d, "full"][flag], f[d, "visible"][flag]
                    require(not (a != b and not truncated), "Visibility flag changed on untruncated text")
                    counts[s, d, "lost_to_truncation", flag] += a and not b
            for view in VIEWS:
                for flag in FLAGS:
                    counts[s, "alias_only", view, flag] += f[DICT[1], view][flag] and not f[DICT[0], view][flag]
            if truncated:
                omitted = [h for h in hits if not visible(h, left, right)]
                partial = [(a, b) for _, a, b in tokens if a < right < b]
                trunc.append(dict(split=s, sample_id=row["sample_id"], target=row["label"],
                                  visible_start=left, visible_end=right, description_length=len(text),
                                  boundary_cuts_lexical_token=int(bool(partial)),
                                  excluded_occurrences=json.dumps([dict(label=labels[h.target],
                                    kind=h.kind, phrase=h.phrase, start=h.start, end=h.end,
                                    crosses_boundary=h.start < right < h.end) for h in omitted])))
    measured_over = {s: totals[s, "truncated"] for s in SPLITS}
    expected = lock["data_contract"]["tokenizer_over_512_by_split"]
    require(measured_over == {"train": expected["train"], "validation": expected["val"], "test": expected["test"]},
            "Tokenizer overflow counts differ from accepted audit")
    require(sum(totals[s, "all"] - totals[s, "nonempty"] for s in SPLITS) == 3, "Empty descriptions")
    summary = []
    for (s, d, view, flag), value in sorted(counts.items()):
        n, ne = totals[s, "all"], totals[s, "nonempty"]
        summary.append(dict(split=s, dictionary=d, visibility=view, flag=flag,
                            count=value, all_records=n, empty=n-ne, nonempty=ne,
                            fraction_all=fraction(value, n), fraction_nonempty=fraction(value, ne)))
    classes = []
    for s in SPLITS:
        for t, label in enumerate(labels):
            n, ne = per_class[s,t,"all"], per_class[s,t,"nonempty"]
            for d in DICT:
                for view in VIEWS:
                    own = per_class[s,t,d,view]
                    classes.append(dict(split=s, target_index=t, target=label, dictionary=d, visibility=view,
                                        support=n, nonempty=ne, own_hits=own, fraction_all=fraction(own,n),
                                        fraction_nonempty=fraction(own,ne)))
        for d in DICT:
            for view in VIEWS:
                require(sum(per_class[s,t,d,view] for t in range(len(labels))) ==
                        counts[s,d,view,"own"], "Class-level reconciliation")
    sample_rows = [e for s in SPLITS for b in ("own_present","other_only","no_label") for e in examples[s,b]]
    for filename, rows in (("split_flags.csv", summary), ("class_support.csv", classes),
                           ("examples.csv", sample_rows), ("truncation_offsets.csv", trunc)):
        save(filename, csv_string(rows))
    audit = dict(rule_sha256=digest(LOCK), source_hashes=receipts, ordered_split_membership_verified=True,
        raw_processed_target_and_text_verified=True, logical_rows_sha256=lock["data_contract"]["processed"]["logical_rows_sha256"],
        row_counts={s: totals[s,"all"] for s in SPLITS}, nonempty={s: totals[s,"nonempty"] for s in SPLITS},
        overflow=measured_over, partial_lexical_token_boundaries=sum(x["boundary_cuts_lexical_token"] for x in trunc),
        package_versions={k: importlib.metadata.version(k) for k in ("tokenizers","pyarrow")},
        unicode_version=unicodedata.unidata_version, python=platform.python_version(),
        tokenizer_backend="tokenizers.Tokenizer, bound DistilBERT WordPiece/tokenizer.json",
        models_loaded=0, inference_runs=0, training_runs=0, deterministic_examples=len(sample_rows))
    save("audit.json", json.dumps(audit, indent=2, ensure_ascii=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer-dir", type=Path, default=DEFAULT_TOKENIZER)
    run(parser.parse_args().tokenizer_dir)
