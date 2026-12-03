"""Verify the checked-in aggregate files and reproduce the reported summaries."""
import csv
import hashlib
import json
import math
import re
import runpy
import stat
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def release_files():
    files = {}
    pending = [ROOT]
    while pending:
        directory = pending.pop()
        for path in directory.iterdir():
            info = path.lstat()
            name = path.relative_to(ROOT).as_posix()
            if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                raise ValueError(f"Unexpected linked path: {name}")
            if path.name == ".git":
                if directory == ROOT and (stat.S_ISDIR(info.st_mode) or stat.S_ISREG(info.st_mode)):
                    continue
                raise ValueError(f"Unexpected Git metadata: {name}")
            if stat.S_ISDIR(info.st_mode):
                pending.append(path)
            elif stat.S_ISREG(info.st_mode):
                files[name] = path
            else:
                raise ValueError(f"Unexpected file type: {name}")
    return files

def verify_files():
    expected = {}
    actual = release_files()
    manifest = actual.pop("SHA256SUMS")
    for line in manifest.read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        if not re.fullmatch(r"[a-f0-9]{64}", digest) or name in expected:
            raise ValueError("Invalid checksum record")
        expected[name] = digest
    if expected.keys() != actual.keys():
        raise ValueError("Candidate file inventory differs from SHA256SUMS")
    for name, path in actual.items():
        if not path.resolve().is_relative_to(ROOT) or path.is_symlink():
            raise ValueError(f"Unexpected linked file: {name}")
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected[name]:
                raise ValueError(f"Checksum mismatch: {name}")
    print(f"Verified {len(expected)} file checksums.")

def original_comparisons():
    identifiers = set()
    for filename, count in [("h1_mitigation", 6), ("h3_imbalance", 6), ("h4_retention", 3)]:
        path = ROOT / "data" / "original" / (filename + ".csv")
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) != count:
            raise ValueError(f"Unexpected number of comparisons in {filename}")
        for row in rows:
            key = row["comparison_id"]
            differences = json.loads(row["paired_seed_differences"])
            if key in identifiers or len(differences) != 5:
                raise ValueError(f"Unexpected comparison or seed count: {key}")
            identifiers.add(key)
            for estimate, field in [(statistics.mean(differences), "mean_difference"),
                                    (statistics.stdev(differences), "sample_sd")]:
                if not math.isclose(estimate, float(row[field]), abs_tol=1e-12, rel_tol=0):
                    raise ValueError(f"Recalculated {field} differs for {key}")
    print("Verified 15 original paired means and 15 sample SDs across five seeds.")

if __name__ == "__main__":
    verify_files()
    original_comparisons()
    for module in ("reference_alignment.py", "encoder_pair.py"):
        runpy.run_path(str(ROOT / "reproduce" / module), run_name="__main__")

