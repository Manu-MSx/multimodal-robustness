"""One fresh Fashion small-membership fit with the accepted LR and a forty-block cosine."""
import argparse
from collections import Counter
import hashlib
import importlib.util
from pathlib import Path
import sys

sys.dont_write_bytecode = True
OUT = Path(__file__).resolve().parent
PROJECT = OUT.parents[3]
PAIR = OUT.with_name("d3_fashion_small_lr_qualification_v1")
PAIR_MANIFEST = "c8905891479d1b490d3a8188720db00a055b802ba1e67bbaf7e6fb800cf34dbe"
PAIR_RUNNER = "3cc9d4e90cb94fe919912d4fd720e990c1bb54a689a00b49787b3c889da49ddd"
ARM, LR, CAP, PREFIX = "horizon40", 0.001, 40, 20


def accepted_core():
    """Configure a private in-memory instance of the audited, single-arm training loop."""
    path = PAIR / "runner.py"
    if hashlib.sha256(path.read_bytes()).hexdigest() != PAIR_RUNNER:
        raise ValueError("Accepted LR-pair runner differs")
    spec = importlib.util.spec_from_file_location("horizon40_accepted_training_core", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # The imported loop reads these three settings for its scheduler, arm limit,
    # journal cap and runner digest. All draws, updates and boundaries stay identical.
    module.CAP, module.ARMS, module.OUT = CAP, {ARM: LR}, OUT
    return module


core = accepted_core()
io = core.io


def accepted_path(entries, relative):
    path = PAIR / relative
    row = entries[relative]
    if (path.is_symlink() or path.stat().st_size != row["bytes"] or io.sha(path) != row["sha256"]):
        raise ValueError(f"Accepted challenger input differs: {relative}")
    return path


def same_tensor(torch, left, right):
    return left.shape == right.shape and left.dtype == right.dtype and torch.equal(left, right)


def verify_prefix_block(torch, block, payload, row, epoch):
    if (payload["context_id"] != "challenger" or payload["completed_epoch"] != epoch
            or row["completed_epoch"] != epoch or payload["held_out_test_accessed"] is not False
            or payload["training_batch_sizes"] != block["sizes"]):
        raise ValueError(f"Challenger block identity or batch lengths differ at {epoch}")
    for field, prior in (("indices", "training_indices"), ("occurrences", "training_occurrences"),
                         ("availability", "training_availability")):
        if not same_tensor(torch, block[field], payload[prior]):
            raise ValueError(f"Challenger {field} differ at {epoch}")
    for field in ("occurrence_stream_sha256", "presentation_sha256", "availability_counts", "training_class_counts"):
        if block[field] != row[field]:
            raise ValueError(f"Challenger {field} differs at {epoch}")


def build_schedule(torch, ids, targets, sampler):
    lookup = {sample: i for i, sample in enumerate(ids)}
    counts, total_masks = Counter(), Counter()
    trace, lengths = hashlib.sha256(), hashlib.sha256()
    blocks, prefix = [], None
    for epoch, within, batch in core.clock.batches("fashion", ids, core.SLOTS, seed=101, blocks=CAP):
        if within == 1:
            block = dict(indices=[], occurrences=[], availability=[], sizes=[])
            blocks.append(block)
            presented, block_trace = hashlib.sha256(), hashlib.sha256()
            mask_counts = dict.fromkeys(core.AVAILABLE, 0)
        if len(blocks) != epoch or within != len(block["sizes"]) + 1 or len(batch) != (64 if within < core.STEPS else 63):
            raise ValueError("Broken block or batch boundary")
        record = core.clock.encoded([epoch, within, batch]) + b"\n"
        trace.update(record)
        block_trace.update(record)
        lengths.update(core.clock.encoded([epoch, within, len(batch)]) + b"\n")
        block["sizes"].append(len(batch))
        for sample, occurrence in batch:
            counts[sample] += 1
            if occurrence != counts[sample]:
                raise ValueError("Discontinuous per-ID occurrence")
            decision = sampler.sample(sample, epoch=occurrence, base_split="train", role="gate_fit")
            image, text = decision.availability
            if not (image or text) or decision.outer_component != "modality_dropout":
                raise ValueError("Unexpected modality dropout decision")
            block["indices"].append(lookup[sample])
            block["occurrences"].append(occurrence)
            block["availability"].append((image, text))
            mask_counts[decision.availability_state] += 1
            presented.update(f"{sample}\t{occurrence}\t{int(image)}\t{int(text)}\tmodality_dropout\n".encode())
        if within != core.STEPS:
            continue
        for field, dtype in (("indices", torch.long), ("occurrences", torch.long), ("availability", torch.bool)):
            block[field] = torch.tensor(block[field], dtype=dtype)
        block.update(occurrence_stream_sha256=block_trace.hexdigest(), presentation_sha256=presented.hexdigest(),
                     availability_counts=mask_counts,
                     training_class_counts=torch.bincount(targets[block["indices"]], minlength=core.WIDTH).tolist())
        total_masks.update(mask_counts)
        if epoch in (PREFIX, CAP):
            facts = dict(steps=sum(len(b["sizes"]) for b in blocks), membership=len(ids), last_batch_size=len(batch),
                         presentations=sum(counts.values()), occurrence_histogram={str(k): v for k, v in Counter(counts.values()).items()},
                         ordered_presentation_trace_sha256=trace.hexdigest(), batch_length_trace_sha256=lengths.hexdigest(),
                         availability_counts=dict(total_masks), sampler_protocol_sha256=sampler.protocol_identity_sha256)
            if epoch == PREFIX:
                prefix = facts
    if (len(blocks) != CAP or facts["presentations"] != CAP * core.SLOTS
            or facts["steps"] != CAP * core.STEPS or set(counts) != set(ids)):
        raise ValueError("Schedule misses authorized presentations")
    return blocks, prefix, facts


def verify_prefix(torch, gate, blocks, first20, entries):
    challenger = "run/challenger"
    membership = io.read(accepted_path(entries, challenger + "/membership.json"))
    if membership != dict(train=list(gate["train"][0]), training_targets=gate["train"][3].tolist(),
                          validation=list(gate["validation"][0])):
        raise ValueError("Challenger training IDs, training labels or validation IDs differ")
    prior = io.read(accepted_path(entries, challenger + "/identity.json"))
    if (first20 != prior["schedule"] or len(prior["training_macro_f1_labels"]) != 128
            or prior["training_macro_f1_labels"] != sorted(gate["train"][3].unique().tolist())
            or prior["validation_primary_labels"] != list(gate["primary_labels"])
            or prior["trainable_initial_tensors"] != gate["record"]["initial_state_tensors"]
            or prior["frozen_state_tensors"] != gate["record"]["frozen_state_tensors"]):
        raise ValueError("Challenger prefix schedule, label basis or parameters disagree")
    receipts = []
    for epoch, block in enumerate(blocks[:PREFIX], 1):
        rel = f"{challenger}/epochs/{epoch:03d}/"
        path = accepted_path(entries, rel + "validation.pt")
        payload = torch.load(path, map_location="cpu", weights_only=False)
        row = io.read(accepted_path(entries, rel + "row.json"))
        verify_prefix_block(torch, block, payload, row, epoch)
        receipts.append(dict(block=epoch, challenger_validation_sha256=entries[rel + "validation.pt"]["sha256"],
                             challenger_row_sha256=entries[rel + "row.json"]["sha256"],
                             occurrence_stream_sha256=block["occurrence_stream_sha256"],
                             presentation_sha256=block["presentation_sha256"], raw_trace_exact=True))
    return dict(accepted_pair_manifest_sha256=PAIR_MANIFEST, challenger_identity_sha256=entries[challenger + "/identity.json"]["sha256"],
                challenger_membership_sha256=entries[challenger + "/membership.json"]["sha256"],
                prefix_blocks=PREFIX, schedule=first20, boundaries=receipts)


def run(project, output):
    if output != OUT or project != PROJECT or OUT.name != "d3_fashion_small_horizon_diagnostic_v1":
        raise ValueError("Unapproved execution namespace")
    from resources import prepare
    with io.writer(output):
        import numpy as np
        import torch
        if io.sha(PAIR / "artifact_manifest.json") != PAIR_MANIFEST:
            raise ValueError("Unexpected LR-pair manifest")
        entries = {e["path"]: e for e in io.read(PAIR / "artifact_manifest.json")["entries"]}
        contract_sha = io.sha(output / "contract.json")
        gate = prepare(project, output)
        core.validate_gate(torch, gate)
        sys.path.insert(0, str(project / "src"))
        from robust_mm.training import regimes
        config = project / "configs/experiments/training_regimes.yaml"
        if (Path(regimes.__file__).resolve() != project / "src/robust_mm/training/regimes.py"
                or io.sha(Path(regimes.__file__)) != "492d9a280906554e9d09b40fbe718b7de782f56e8abe2981f898813d426e4545"
                or io.sha(config) != "35f03aa69f4e7c9be5e6557b62f5f06dff8fbc098331a95c898d0c21181f4b1c"):
            raise ValueError("Changed sampler or configuration")
        sampler = regimes.TrainingRegimeSampler(dataset_id="fashion", regime="modality_dropout", run_seed=101,
                  authorized_sample_ids=gate["train"][0], authorized_role="gate_fit", config_path=config)
        blocks, first20, schedule = build_schedule(torch, gate["train"][0], gate["train"][3], sampler)
        if schedule["occurrence_histogram"] != {"60": 6379, "61": 20}:
            raise ValueError("Incorrect terminal occurrence histogram")
        receipt = verify_prefix(torch, gate, blocks, first20, entries)
        io.ensure_json(output / "stream_prefix.json", receipt)
        schedule.update(horizon=CAP, contract_sha256=contract_sha, stream_prefix_sha256=io.sha(output / "stream_prefix.json"),
                        accepted_pair_manifest_sha256=PAIR_MANIFEST, accepted_training_core_sha256=PAIR_RUNNER)
        root = output / "run"
        io.directory(root)
        if any(p.name != ARM or p.is_symlink() or not p.is_dir() for p in root.iterdir()):
            raise ValueError("Unexpected training arm")
        if io.sha(output / "contract.json") != contract_sha:
            raise ValueError("Execution contract changed during preparation")
        digest = core.run_arm(torch, np, output, ARM, gate["model"], gate, blocks, schedule)
        io.ensure_json(output / "training_complete.json", dict(state="complete", results_sha256={ARM: digest},
                       execution_binding_sha256=gate["record"]["execution_binding_sha256"],
                       optimizer_updates=CAP * core.STEPS, presentations=CAP * core.SLOTS,
                       producer_first_peak_at_cap=True, held_out_test_accessed=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    run(args.project_root.resolve(), args.output_root.resolve())
