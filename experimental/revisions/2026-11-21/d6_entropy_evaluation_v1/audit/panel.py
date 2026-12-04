"""Append verified Entropy records to the immutable, post hoc D6 comparator panel."""
import csv
import errno
import hashlib
import io
import json
import math
import os
import statistics
import tempfile
from pathlib import Path

SEEDS = (101, 211, 307, 401, 503)
DATASETS = ("fashion", "mmimdb", "n24news")
TEST_SIZE = {"fashion": 3555, "mmimdb": 7799, "n24news": 6096}
PRIMARY_SIZE = {"fashion": 120, "mmimdb": 23, "n24news": 24}
ARCH = "entropy_weighted_late_fusion"
PRIOR = {
    "scores": "66455ce57b3dcb5bceb4ab3ccb02cb4d09b89096da8eff6c72e9dd626e112f0b",
    "panel": "56f4c2c6c39effbd339c6694387b6d296ff590a3dcdfc57e774b7ba691146e91",
}
PROTOCOL = ("Parameter-free clean Entropy from two branches of one selected jointly trained "
            "Late model. Existing branch temperatures from the temperature_fit role. "
            "T4 FP32 branch inference and float64 fusion.")
MM_PROTOCOL = " Seed-specific global threshold selected on fused outer validation."
SCOPE = ("Descriptive post hoc clean-test panel. Existing final test results were visible "
         "when this follow-up was authorized. Each row retains its own fitting and selection "
         "protocol. The historical recipes do not establish matched optimization or convergence. "
         "The October trainer bytes were unavailable. The new MM-IMDb grid, inclusive decisions "
         "and first-exact-tie rule were prespecified by the 21 November decision. "
         "H4 and confirmatory results retain their original scope.")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _read_prior(path, kind):
    raw = Path(path).read_bytes()
    require(sha(raw) == PRIOR[kind], "prior " + kind + " digest mismatch")
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""))
    rows = list(reader)
    require(raw.endswith(b"\n"), "prior row terminator missing")
    newline = "\r\n" if raw.endswith(b"\r\n") else "\n"
    return raw, reader.fieldnames, rows, newline


def _encode(fields, rows, newline, header=True):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=fields, lineterminator=newline)
    if header:
        writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


def _publish(path, data):
    # This location is downstream of the single-controller lock. Hard-linking a synced
    # private temp file implements complete-if-absent even for accidental concurrent calls.
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        require(path.read_bytes() == data, f"conflicting existing publication {path}")
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".panel-", delete=False) as out:
        tmp = Path(out.name)
        try:
            out.write(data)
            out.flush()
            os.fsync(out.fileno())
        except BaseException:
            out.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        try:
            if os.name == 'nt':
                os.rename(tmp, path)  # Windows refuses an existing destination.
            else:
                os.link(tmp, path)
        except FileExistsError:
            require(path.read_bytes() == data, f"conflicting concurrent publication {path}")
        except OSError as err:
            unsupported = {errno.EPERM, errno.EACCES, errno.ENOSYS, errno.EOPNOTSUPP, errno.EXDEV}
            if os.name == "nt" or err.errno not in unsupported:
                raise
            # Drive-mounted filesystems can refuse hard links. The enclosing controller
            # serializes this directory. Verify its ownership before using POSIX rename.
            owner = json.loads((path.parent.parent / "active_writer" / "owner.json").read_bytes())
            import socket
            require(owner == {"host": socket.gethostname(), "pid": os.getpid()}, "controller ownership")
            if path.exists():
                require(path.read_bytes() == data, f"conflicting existing publication {path}")
            else:
                tmp.rename(path)
        require(path.read_bytes() == data, f"publication readback mismatch {path}")
    finally:
        tmp.unlink(missing_ok=True)


def _check_summaries(scores, panel):
    groups = {}
    for row in scores:
        group = groups.setdefault((row["dataset"], row["architecture"]), {})
        seed = int(row["seed"])
        require(seed not in group, "duplicate seed")
        group[seed] = float(row["macro_f1_primary"])
    seen = set()
    for row in panel:
        key = row["dataset"], row["architecture"]
        require(key not in seen and key in groups, "summary group differs")
        seen.add(key)
        group = groups[key]
        require(int(row["n"]) == 5 and set(group) == set(SEEDS), "seed set")
        for s in SEEDS:
            require(float(row[f"seed_{s}"]) == group[s], "summary seed score differs")
        for field, value in (("mean_clean_test_macro_f1", statistics.mean(group.values())),
                             ("sample_sd_ddof1", statistics.stdev(group.values()))):
            require(math.isclose(float(row[field]), value, abs_tol=2e-13, rel_tol=0),
                    "aggregate differs: " + field)
    require(seen == set(groups), "missing summary")


def build_panel(cells, prior_scores, prior_panel, out_dir):
    old_scores, fields, rows, newline = _read_prior(prior_scores, "scores")
    old_panel, panel_fields, panel, panel_newline = _read_prior(prior_panel, "panel")
    require(len(rows) == 75 and len(panel) == 15, "prior size")
    _check_summaries(rows, panel)
    expected = {(d, s) for d in DATASETS for s in SEEDS}
    by_key = {(c["dataset"], int(c["seed"])): c for c in cells}
    require(len(cells) == 15 and set(by_key) == expected, "test-cell roster")
    new_rows, new_panel = [], []
    for d in DATASETS:
        protocol = PROTOCOL + (MM_PROTOCOL if d == "mmimdb" else " Argmax over reconstructed logits.")
        scores = []
        for s in SEEDS:
            c = by_key[d, s]
            value = float(c["macro_f1_primary"])
            threshold = c["threshold"]
            require(0 <= value <= 1 and int(c["test_examples"]) == TEST_SIZE[d]
                    and int(c["primary_labels"]) == PRIMARY_SIZE[d], "test design or score mismatch")
            if d == "mmimdb":
                require(threshold in (.30, .40, .50, .60, .70), "invalid frozen threshold")
            else:
                require(threshold is None, "unexpected argmax threshold")
            require(c["producer_run"] and c["score_source"] and len(c["checkpoint_sha256"]) == 64
                    and all(ch in "0123456789abcdef" for ch in c["checkpoint_sha256"]), "source binding")
            scores.append(value)
            new_rows.append(dict(context_id=f"{d}__entropy__seed-{s}", dataset=d, architecture=ARCH,
                                 seed=s, run_id=c["producer_run"], macro_f1_primary=value,
                                 score_source=c["score_source"], checkpoint_sha256=c["checkpoint_sha256"],
                                 threshold=threshold, test_examples=TEST_SIZE[d],
                                 primary_labels=PRIMARY_SIZE[d], training_protocol=protocol))
        new_panel.append(dict(dataset=d, architecture=ARCH, n=5,
                              **{f"seed_{s}": score for s, score in zip(SEEDS, scores)},
                              mean_clean_test_macro_f1=statistics.mean(scores),
                              sample_sd_ddof1=statistics.stdev(scores), test_examples=TEST_SIZE[d],
                              primary_labels=PRIMARY_SIZE[d], training_protocol=protocol))
    _check_summaries(rows + new_rows, panel + new_panel)
    products = {
        "entropy_seed_scores.csv": _encode(fields, new_rows, newline),
        "entropy_summary.csv": _encode(panel_fields, new_panel, panel_newline),
        "combined_seed_scores.csv": old_scores + _encode(fields, new_rows, newline, False),
        "combined_panel.csv": old_panel + _encode(panel_fields, new_panel, panel_newline, False),
    }
    for name, old, before, expected_count in (
            ("combined_seed_scores.csv", old_scores, rows, 90),
            ("combined_panel.csv", old_panel, panel, 18)):
        full = products[name]
        published = list(csv.DictReader(io.StringIO(full.decode("utf-8-sig"), newline="")))
        require(full.startswith(old) and published[:len(before)] == before
                and len(published) == expected_count, "inherited row or source binding changed")
    receipt = dict(scope=SCOPE, prior_sha256=PRIOR, exact_prior_csv_prefix=True,
                   old_seed_rows=75, new_seed_rows=15, combined_seed_rows=90,
                   old_summaries=15, new_summaries=3, combined_summaries=18, sd_ddof=1,
                   outputs={p: dict(sha256=sha(b), bytes=len(b)) for p, b in products.items()})
    products["panel_receipt.json"] = (json.dumps(receipt, indent=2) + "\n").encode()
    out = Path(out_dir)
    # Precheck every existing product so a conflicting prior publication stops this invocation.
    for name, data in products.items():
        require(not (out / name).exists() or (out / name).read_bytes() == data,
                "conflicting existing product " + name)
    for name, data in products.items():
        _publish(out / name, data)
    return receipt
