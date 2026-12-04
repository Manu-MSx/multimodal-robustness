"""Train the single Fashion large arm against the frozen small cosine-40 comparison."""
import argparse
import hashlib
import importlib.util
import math
from pathlib import Path
import sys

sys.dont_write_bytecode = True
OUT = Path(__file__).resolve().parent
PROJECT = OUT.parents[3]
HORIZON = OUT.with_name("d3_fashion_small_horizon_diagnostic_v1")
HORIZON_MANIFEST = "b876ce71e3e1502fc45daa70f97fa43719da43c8ff616565ac07f9cd37ddd175"
HORIZON_RUNNER = "12f422677e58665df81e659cdaa1e700d9c71a703c963e50ca02facb8a6df1f4"
CONTRACT_SHA = "b6cc109ba698c9e041dc9e6539611691ab7ad2655aa4ef41a15dcf1760f08620"
ARM, CAP, LR, SMALL, LARGE = "large", 40, .001, 6399, 9599
CLOCK_FIELDS = ("completed_epoch", "optimizer_updates", "cumulative_optimizer_updates", "training_sample_count",
                "cumulative_presentations", "learning_rate_before_epoch", "learning_rate_after_epoch",
                "validation_sample_count")


def load_horizon():
    source = HORIZON / "runner.py"
    if hashlib.sha256(source.read_bytes()).hexdigest() != HORIZON_RUNNER:
        raise ValueError("Accepted horizon runner identity differs")
    spec = importlib.util.spec_from_file_location("large_accepted_horizon_core", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # Isolated module instance. SMALL names the permitted training row count in
    # the paired runner's gate. All numerical training and validation code is reused.
    module.core.SMALL = LARGE
    module.core.ARMS = {ARM: LR}
    module.core.OUT = OUT
    return module


horizon = load_horizon()
core, io = horizon.core, horizon.io


def accepted_path(entries, relative):
    path = HORIZON / relative
    pin = entries[relative]
    if path.is_symlink() or path.stat().st_size != pin["bytes"] or io.sha(path) != pin["sha256"]:
        raise ValueError(f"Accepted small payload differs: {relative}")
    return path


def check_candidate(first20, schedule):
    clock = core.checked_json(core.CONTRACT / "exposure_clock_audit.json",
                 "376666c715dab947d08595a22316425d41599e52fb917f98c0e0a82727c16ff6")["fashion"]["large"]
    dropout = core.checked_json(core.CONTRACT / "dropout_audit.json",
                 "ac028ea0fff2bf75c61d560958f3ee3fa808d9ef3dfdb1880264770a2a206f7f")["fashion"]
    if (any(first20[k] != value for k, value in clock.items())
            or first20["availability_counts"] != dropout["availability_counts"]["large"]
            or first20["sampler_protocol_sha256"] != dropout["sampler_protocol_sha256"]
            or schedule["occurrence_histogram"] != {str(CAP): LARGE}):
        raise ValueError("Large schedule differs from the accepted permutation or regime")


def check_clock(row, epoch):
    before = max(0, epoch - 1)
    expected = dict(completed_epoch=epoch, optimizer_updates=core.STEPS if epoch else 0,
                    cumulative_optimizer_updates=epoch * core.STEPS, training_sample_count=core.SLOTS if epoch else 0,
                    cumulative_presentations=epoch * core.SLOTS, validation_sample_count=core.VALIDATION)
    if any(row[k] != value for k, value in expected.items()):
        raise ValueError(f"Small update, exposure or validation clock differs at {epoch}")
    for k, phase in (("learning_rate_before_epoch", before), ("learning_rate_after_epoch", epoch)):
        if not math.isclose(row[k], LR * (1 + math.cos(math.pi * phase / CAP)) / 2, rel_tol=1e-12, abs_tol=1e-18):
            raise ValueError(f"Small cosine clock differs at {epoch}")
    return {k: row[k] for k in CLOCK_FIELDS}


def assign_masks(torch, table, rows, occurrences, availability):
    """Index by shared member and occurrence; zero is the unfilled sentinel."""
    if (rows.dtype != torch.long or occurrences.dtype != torch.long or availability.dtype != torch.bool
            or rows.ndim != 1 or occurrences.shape != rows.shape or availability.shape != (len(rows), 2)
            or not availability.any(dim=1).all() or (rows < -1).any() or (rows >= table.shape[0]).any()
            or (occurrences < 1).any()):
        raise ValueError("Invalid presentation rows, occurrences or masks")
    eligible = (rows >= 0) & (occurrences <= table.shape[1])
    keys = rows[eligible] * table.shape[1] + occurrences[eligible] - 1
    flat = table.view(-1)
    if keys.unique().numel() != len(keys) or (flat[keys] != 0).any():
        raise ValueError("Duplicate shared ID occurrence")
    masks = availability[eligible].to(torch.uint8)
    flat[keys] = masks[:, 0] + 2 * masks[:, 1]


def check_shared(torch, small, large):
    if (small.shape != large.shape or (small == 0).any() or (large == 0).any()
            or not torch.equal(small, large)):
        raise ValueError("Missing or mismatching common ID-occurrence masks")
    return hashlib.sha256(small.contiguous().numpy().tobytes()).hexdigest()


def comparison(torch, gate, blocks, schedule, entries):
    prefix = "run/horizon40/"
    mem = io.read(accepted_path(entries, prefix + "membership.json"))
    prior = io.read(accepted_path(entries, prefix + "identity.json"))
    large_ids, _, _, large_targets = gate["train"]
    small_ids = mem["train"]
    lookup = {sample: i for i, sample in enumerate(small_ids)}
    large_to_small = torch.tensor([lookup.get(sample, -1) for sample in large_ids], dtype=torch.long)
    shared_positions = large_to_small >= 0
    common_labels = torch.tensor(mem["training_targets"])[large_to_small[shared_positions]]
    if (len(lookup) != SMALL or len(small_ids) != SMALL or len(large_ids) != LARGE
            or int(shared_positions.sum()) != SMALL or not torch.equal(common_labels, large_targets[shared_positions])
            or len(large_targets.unique()) != 136 or len(common_labels.unique()) != 128
            or mem["validation"] != list(gate["validation"][0]) or prior["validation_primary_labels"] != list(gate["primary_labels"])
            or prior["trainable_initial_tensors"] != gate["record"]["initial_state_tensors"]
            or prior["frozen_state_tensors"] != gate["record"]["frozen_state_tensors"]):
        raise ValueError("Shared IDs, labels, validation or resources differ")
    for key in ("steps", "presentations", "last_batch_size", "batch_length_trace_sha256", "sampler_protocol_sha256"):
        if schedule[key] != prior["schedule"][key]:
            raise ValueError(f"Large and small clocks or sampler differ: {key}")
    if schedule["ordered_presentation_trace_sha256"] == prior["schedule"]["ordered_presentation_trace_sha256"]:
        raise ValueError("Distinct memberships have identical ordered stream digest")
    small_masks = torch.zeros((SMALL, CAP), dtype=torch.uint8)
    large_masks = torch.zeros_like(small_masks)
    clocks, boundaries = [], []
    for epoch in range(CAP + 1):
        rel = prefix + f"epochs/{epoch:03d}/"
        row = io.read(accepted_path(entries, rel + "row.json"))
        clocks.append(check_clock(row, epoch))
        if not epoch:
            continue
        saved = torch.load(accepted_path(entries, rel + "validation.pt"), map_location="cpu", weights_only=True)
        block = blocks[epoch - 1]
        if (saved["context_id"] != "horizon40" or saved["completed_epoch"] != epoch
                or saved["held_out_test_accessed"] is not False or saved["training_batch_sizes"] != block["sizes"]
                or block["sizes"] != [64] * (core.STEPS - 1) + [63]
                or saved["training_indices"].shape != (core.SLOTS,) or (saved["training_indices"] < 0).any()
                or (saved["training_indices"] >= SMALL).any() or block["indices"].shape != (LARGE,)
                or not torch.equal(block["indices"].sort().values, torch.arange(LARGE))
                or not (block["occurrences"] == epoch).all()):
            raise ValueError(f"Small trace, large complete pass or minibatch lengths differ at {epoch}")
        assign_masks(torch, small_masks, saved["training_indices"], saved["training_occurrences"], saved["training_availability"])
        assign_masks(torch, large_masks, large_to_small[block["indices"]], block["occurrences"], block["availability"])
        boundaries.append(dict(block=epoch, small_validation_sha256=entries[rel + "validation.pt"]["sha256"],
                               small_row_sha256=entries[rel + "row.json"]["sha256"],
                               small_presentation_sha256=row["presentation_sha256"], large_presentation_sha256=block["presentation_sha256"]))
    digest = check_shared(torch, small_masks, large_masks)
    receipt = dict(accepted_small_manifest_sha256=HORIZON_MANIFEST,
                   small_identity_sha256=entries[prefix + "identity.json"]["sha256"],
                   small_membership_sha256=entries[prefix + "membership.json"]["sha256"], shared_members=SMALL,
                   shared_presentations=SMALL * CAP, shared_mask_sha256=digest,
                   shared_mask_encoding="uint8 image + 2*text; small membership row, occurrence 1..40 column",
                   batch_length_trace_sha256=schedule["batch_length_trace_sha256"], small_schedule=prior["schedule"],
                   large_schedule=schedule, small_clock=clocks, boundaries=boundaries)
    return receipt


def run(project, output):
    if output != OUT or project != PROJECT or OUT.name != "d3_fashion_size_comparison_v1":
        raise ValueError("Unapproved execution namespace")
    from resources import prepare
    with io.writer(output):
        import numpy as np
        import torch
        contract_sha = io.sha(output / "contract.json")
        if contract_sha != CONTRACT_SHA:
            raise ValueError("Frozen size comparison contract differs")
        if io.sha(HORIZON / "artifact_manifest.json") != HORIZON_MANIFEST:
            raise ValueError("Unexpected accepted small manifest")
        entries = {r["path"]: r for r in io.read(HORIZON / "artifact_manifest.json")["entries"]}
        gate = prepare(project, output)
        if gate["record"]["contract_sha256"] != contract_sha:
            raise ValueError("Resource preflight bound to a different size contract")
        core.validate_gate(torch, gate)
        sys.path.insert(0, str(project / "src"))
        from robust_mm.training import regimes
        config = project / "configs/experiments/training_regimes.yaml"
        if (Path(regimes.__file__).resolve() != project / "src/robust_mm/training/regimes.py"
                or io.sha(Path(regimes.__file__)) != "492d9a280906554e9d09b40fbe718b7de782f56e8abe2981f898813d426e4545"
                or io.sha(config) != "35f03aa69f4e7c9be5e6557b62f5f06dff8fbc098331a95c898d0c21181f4b1c"):
            raise ValueError("Changed modality-dropout sampler or configuration")
        sampler = regimes.TrainingRegimeSampler(dataset_id="fashion", regime="modality_dropout", run_seed=101,
                  authorized_sample_ids=gate["train"][0], authorized_role="gate_fit", config_path=config)
        blocks, first20, schedule = horizon.build_schedule(torch, gate["train"][0], gate["train"][3], sampler)
        check_candidate(first20, schedule)
        receipt = comparison(torch, gate, blocks, schedule, entries)
        io.ensure_json(output / "stream_comparison.json", receipt)
        binding = dict(schedule, horizon=CAP, contract_sha256=contract_sha, stream_comparison_sha256=io.sha(output / "stream_comparison.json"),
                       accepted_small_manifest_sha256=HORIZON_MANIFEST, accepted_training_core_sha256=horizon.PAIR_RUNNER,
                       accepted_horizon_runner_sha256=HORIZON_RUNNER)
        root = output / "run"
        io.directory(root)
        if any(p.name != ARM or p.is_symlink() or not p.is_dir() for p in root.iterdir()):
            raise ValueError("Unexpected training arm")
        if io.sha(output / "contract.json") != contract_sha:
            raise ValueError("Execution contract changed during preparation")
        result = core.run_arm(torch, np, output, ARM, gate["model"], gate, blocks, binding)
        for epoch, expected in enumerate(receipt["small_clock"]):
            row = io.read(root / ARM / f"epochs/{epoch:03d}/row.json")
            if any(row[k] != value for k, value in expected.items()):
                raise ValueError(f"Actual optimizer, LR or validation clocks differ at {epoch}")
        io.ensure_json(output / "training_complete.json", dict(state="complete", results_sha256={ARM: result},
                       execution_binding_sha256=gate["record"]["execution_binding_sha256"],
                       optimizer_updates=CAP * core.STEPS, presentations=CAP * core.SLOTS,
                       producer_first_peak_at_cap=True, held_out_test_accessed=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    run(args.project_root.resolve(), args.output_root.resolve())
