"""Non-model identity, timing, and durable evidence operations for the one-shot probe."""
import hashlib
import json
import os
from pathlib import Path
import time


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=True, allow_nan=False).encode()).hexdigest()


def sha(path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def atomic(path, write):
    temp = path.with_suffix(path.suffix + ".part")
    with temp.open("wb") as stream:
        write(stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def write_json(path, data):
    body = json.dumps(data, indent=2, sort_keys=True, allow_nan=False).encode() + b"\n"
    atomic(path, lambda stream: stream.write(body))


def check_binding(found, expected):
    check(found == expected, "checkpoint/shard context, ordering or target binding mismatch")


def check_row(row):
    allowed = {"head_fit": "train", "temp_fit": "train", "gate_fit": "train",
               "validation": "validation", "validation_donor": "validation"}
    check(row["role"] in allowed and row["split"] == allowed[row["role"]], "forbidden split/role")
    check(type(row["target"]) is int and 0 <= row["target"] < 142, "invalid fixed-order Fashion target")


class Evidence:
    def __init__(self, folder, start, deadline):
        self.folder = folder
        self.start = start
        self.deadline = deadline
        self.events = []
        self.details = {}

    def guard(self):
        if time.monotonic() >= self.deadline:
            raise TimeoutError("bounded benchmark reached internal stop time")

    def persist(self):
        write_json(self.folder / "progress.json",
                   {"schema": "d8-timing-v1", "timings": self.events, "checks": self.details,
                    "elapsed_s": time.monotonic() - self.start, "production_authorized": False})

    def measure(self, name, func, count, **meta):
        import torch
        self.guard()
        cuda = torch.cuda.is_initialized()
        if cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        begin = time.perf_counter()
        result = func()
        if torch.cuda.is_initialized():
            torch.cuda.synchronize()
        seconds = time.perf_counter() - begin
        self.events.append(dict(stage=name, n=count, seconds=seconds,
                                peak_allocated_bytes=(torch.cuda.max_memory_allocated()
                                                      if torch.cuda.is_initialized() else None), **meta))
        if len(self.events) < 4 or len(self.events) % 8 == 0 or self.events[-2]["stage"] != name:
            self.persist()
        return result
