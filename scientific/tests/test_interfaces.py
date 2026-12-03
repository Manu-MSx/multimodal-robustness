"""Synthetic-only contract tests for the installed scientific interfaces."""
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from robust_mm.data.corruption_manifest import derive_corruption_seed
from robust_mm.data.schema import AvailabilityMask, MultimodalSample, TaskTargetKind
from robust_mm.data.text_corruptions import corrupt_text, load_text_corruption_config
from robust_mm.evaluation import task_metrics as metrics
from robust_mm.training.roles import RoleRecord, build_training_role_manifest, load_training_role_manifest, write_training_role_manifest
from robust_mm.training.roster import validate_final_seed_order


class MetricTests(unittest.TestCase):
    def test_single_label_bases(self):
        for dataset, split, width, basis in [
            ("fashion", "test", 142, 120), ("fashion", "validation", 142, 132),
            ("n24news", "test", 24, 24),
        ]:
            with self.subTest(dataset=dataset, split=split):
                logits = np.zeros((3, width))
                logits[[0, 1, 2], [0, 1, 1]] = 2
                evaluate = getattr(metrics, "evaluate_" + dataset)
                result = evaluate(logits, [0, 0, 1], sample_ids=["a", "b", "c"], split=split)
                self.assertEqual(len(result.primary_label_indices), basis)
                self.assertAlmostEqual(result.metrics["accuracy"], 2 / 3)
                # F1 for each of the two represented toy classes is 2/3.
                self.assertAlmostEqual(result.metrics["macro_f1_primary"], (4 / 3) / basis)
                if dataset == "fashion":
                    self.assertAlmostEqual(result.metrics["macro_f1_fixed_142"], (4 / 3) / 142)
                else:
                    self.assertEqual(result.label_order[:2], ("Art & Design", "Automobiles"))

    def test_order_and_invalid_rows(self):
        logits = np.zeros((2, 142))
        for ids, targets in [(["a", "a"], [0, 1]), (["a"], [0, 1]), (["a", "b"], [0, 142])]:
            with self.assertRaises(ValueError):
                metrics.evaluate_fashion(logits, targets, sample_ids=ids, split="test")
        with self.assertRaises(ValueError):
            metrics.evaluate_n24news(logits, [0, 1], sample_ids=["a", "b"], split="test")

    def test_validation_threshold_and_inclusive_decision(self):
        logits = np.full((2, 23), -5.0)
        targets = np.zeros((2, 23), dtype=int)
        logits[0, 0] = 0.0  # sigmoid equals 0.5 exactly
        targets[0, 0] = 1
        identity = metrics.MMIMDB_MODELING_LABEL_SPACE_IDENTITY
        select = metrics.select_global_multilabel_threshold
        fit = select(targets, logits, [.5, .4, .6], split="validation", label_space_identity=identity)
        self.assertEqual(fit.threshold, .5)  # .4 ties, later in supplied grid
        self.assertEqual(fit.label_order[:2], ("Drama", "Comedy"))
        result = metrics.evaluate_mmimdb(logits, targets, sample_ids=["a", "b"], split="test",
                                         label_space_identity=identity, threshold=fit.threshold)
        self.assertAlmostEqual(result.metrics["macro_f1_primary"], 1 / 23)
        self.assertAlmostEqual(result.metrics["micro_f1"], 1)
        self.assertAlmostEqual(result.metrics["map_auprc"], 1 / 23)
        for split, label_id in [("test", identity), ("validation", "different-codebook")]:
            with self.assertRaises(ValueError):
                select(targets, logits, [.5], split=split, label_space_identity=label_id)
        with self.assertRaises(ValueError):
            metrics.evaluate_mmimdb(logits, targets, sample_ids=["a", "b"], split="test",
                                    label_space_identity=identity, threshold=None)


class RoleAndInputTests(unittest.TestCase):
    def test_final_seed_order(self):
        validate_final_seed_order([101, 211, 307, 401, 503])
        for invalid in [(17, 211, 307, 401, 503), (211, 101, 307, 401, 503), (101, 211)]:
            with self.assertRaises(ValueError):
                validate_final_seed_order(invalid)

    def test_training_roles_and_integrity(self):
        records = [RoleRecord(f"toy-{i}", "train", i % 2, "pair" if i < 2 else None)
                   for i in range(10)]
        def assign(rows):
            return build_training_role_manifest(dataset_id="fashion", split_manifest_sha256="0"*64,
                                                target_kind="multiclass", label_count=2, records=rows)
        a = assign(records)
        self.assertEqual(a.role_counts, {"head_fit": 7, "temperature_fit": 1, "gate_fit": 2})
        self.assertEqual(a.assignment_seed, 42)
        self.assertEqual(a.assignment_map["toy-0"], a.assignment_map["toy-1"])
        self.assertEqual(a.sha256, assign(records[::-1]).sha256)
        for bad in [records + records[:1], [replace(records[0], outer_split="validation")],
                    [replace(records[0], target=2)]]:
            with self.assertRaises(ValueError):
                assign(bad)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "toy.json"
            write_training_role_manifest(a, path)
            self.assertEqual(load_training_role_manifest(path, expected_sha256=a.sha256), a)
            with self.assertRaises(ValueError):
                load_training_role_manifest(path, expected_sha256="f"*64)

    def test_raw_availability(self):
        sample = MultimodalSample("toy", None, "", 1, "fashion", TaskTargetKind.MULTICLASS,
                                  AvailabilityMask(False, True))
        self.assertEqual(sample.availability.as_tuple(), (False, True))
        for change in [dict(text=None), dict(availability=AvailabilityMask(False, False)),
                       dict(availability=AvailabilityMask(True, True)),
                       dict(target_kind=TaskTargetKind.MULTILABEL)]:
            with self.assertRaises(ValueError):
                replace(sample, **change)
        with self.assertRaises(ValueError):
            AvailabilityMask(0, True)

    def test_seed_and_frozen_perturbations(self):
        opts = dict(sample_id="toy-a", corruption_family="token_deletion", severity="severe", global_seed=42)
        seed = derive_corruption_seed(**opts)
        self.assertEqual(seed, 8855445238883260982)
        with self.assertRaises(ValueError):
            derive_corruption_seed(**dict(opts, global_seed=False))
        self.assertNotEqual(seed, derive_corruption_seed(**dict(opts, global_seed=101)))
        words = "a b c d e f g h"
        self.assertEqual(corrupt_text(words, "token_deletion", "severe", seed), "a b e f g")
        self.assertEqual(corrupt_text(words, "truncation", "medium", seed), "a b c d")
        self.assertEqual(corrupt_text("  a  b", "clean", "clean", seed), "  a  b")
        with self.assertRaises(ValueError):
            corrupt_text(words, "token_deletion", .99, seed)
        first = load_text_corruption_config()
        first["corruptions"]["truncation"]["values"]["medium"] = .9
        self.assertEqual(load_text_corruption_config()["corruptions"]["truncation"]["values"]["medium"], .5)
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp)/"bad.yaml"
            bad.write_text("schema: {name: other, version: 1}", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_text_corruption_config(bad)

