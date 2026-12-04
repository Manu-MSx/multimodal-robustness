"""Materialize evidence for the seed-101 candidate fusion schedule using IDs only."""
import csv
import hashlib
import json
from collections import Counter
from itertools import count, islice
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXPECTED = {'fashion': (6399, 9599), 'mmimdb': (3110, 4666), 'n24news': (9809, 14714)}


def encoded(value):
    return json.dumps(value, separators=(',', ':'), ensure_ascii=False).encode('utf-8')


def stream(dataset, ids, seed):
    for occurrence in count(1):
        def order_key(sample_id):
            key = ['d3-fusion-order-v1', dataset, seed, occurrence, sample_id]
            return hashlib.sha256(encoded(key)).digest(), sample_id.encode('utf-8')
        for sample_id in sorted(ids, key=order_key):
            yield sample_id, occurrence


def batches(dataset, ordered_ids, large_count, seed=101, blocks=20):
    ids = tuple(ordered_ids)
    if not ids or len(ids) != len(set(ids)) or large_count < len(ids) or blocks < 1:
        raise ValueError('Invalid membership or clock')
    sequence = stream(dataset, ids, seed)
    for block in range(1, blocks + 1):
        for start in range(0, large_count, 64):
            size = min(64, large_count - start)
            yield block, 1 + start // 64, tuple(islice(sequence, size))


def observe(dataset, membership, large_count):
    counts = Counter()
    trace = hashlib.sha256()
    sizes = hashlib.sha256()
    for step, (block, within, batch) in enumerate(batches(dataset, membership, large_count), 1):
        expected = min(64, large_count - (within - 1) * 64)
        assert len(batch) == expected
        for sample_id, occurrence in batch:
            counts[sample_id] += 1
            assert occurrence == counts[sample_id]
        trace.update(encoded([block, within, batch]) + b'\n')
        sizes.update(encoded([block, within, len(batch)]) + b'\n')
    assert set(counts) == set(membership)
    assert sum(counts.values()) == 20 * large_count
    assert step == 20 * ((large_count + 63) // 64) and block == 20
    return dict(steps=step, presentations=sum(counts.values()), membership=len(membership),
                last_batch_size=expected, occurrence_histogram=dict(sorted(Counter(counts.values()).items())),
                ordered_presentation_trace_sha256=trace.hexdigest(), batch_length_trace_sha256=sizes.hexdigest())


def audit():
    result = {}
    for dataset, (small_count, large_count) in EXPECTED.items():
        path = ROOT / 'roles' / (dataset + '_roles.csv')
        with path.open(encoding='utf-8-sig',newline='') as f:
            rows = list(csv.DictReader(f))
        small = [r['sample_id'] for r in rows if r['role'] == 'fusion_small']
        large = small + [r['sample_id'] for r in rows if r['role'] == 'fusion_increment']
        assert len(small) == small_count and len(large) == large_count and set(small) < set(large)
        pair = {name: observe(dataset, members, large_count) for name, members in [('small', small), ('large', large)]}
        assert pair['small']['batch_length_trace_sha256'] == pair['large']['batch_length_trace_sha256']
        assert pair['large']['occurrence_histogram'] == {20: large_count}
        extra = (20 * large_count) % small_count
        assert pair['small']['occurrence_histogram'] == {30: small_count-extra, 31: extra}
        pair['candidate_manifest_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
        result[dataset] = pair
    return result


if __name__ == '__main__':
    data = (json.dumps(audit(), sort_keys=True, indent=2) + '\n').encode()
    path = ROOT / 'exposure_clock_audit.json'
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError('Clock differs from recorded audit')
    else:
        with path.open('xb') as f:
            f.write(data)
    print('Verified schedule for all six candidate memberships.')

