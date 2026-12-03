"""Hand-checkable CPU example using invented classes, records and words."""
from robust_mm.data.corruption_manifest import derive_corruption_seed
from robust_mm.data.schema import AvailabilityMask, MultimodalSample, TaskTargetKind
from robust_mm.data.text_corruptions import corrupt_text
from robust_mm.evaluation.task_metrics import evaluate_fashion
from robust_mm.training.roles import RoleRecord, build_training_role_manifest


def main():
    sample = MultimodalSample("toy-a", None, "one two three four", 0, "fashion",
                              TaskTargetKind.MULTICLASS, AvailabilityMask(False, True))
    seed = derive_corruption_seed(sample_id=sample.sample_id, corruption_family="truncation",
                                  severity="medium", global_seed=42)
    shortened = corrupt_text(sample.text, "truncation", "medium", seed)
    roles = build_training_role_manifest(
        dataset_id="fashion", split_manifest_sha256="0" * 64, target_kind="multiclass",
        label_count=2, records=[RoleRecord(f"toy-train-{i}", "train", i % 2) for i in range(10)],
    )
    # Three invented rows, targets 0, 0, 1 and predictions 0, 1, 1.
    logits = [[1.0 if col == pred else 0.0 for col in range(142)] for pred in (0, 1, 1)]
    score = evaluate_fashion(logits, [0, 0, 1], sample_ids=["toy-a", "toy-b", "toy-c"], split="test")
    print(f"Text-only availability {sample.availability.as_tuple()}; medium prefix '{shortened}'")
    print(f"Synthetic training roles: {dict(roles.role_counts)}")
    print(f"Synthetic accuracy {score.metrics['accuracy']:.6f}; "
          f"Macro-F1 on test basis {score.metrics['macro_f1_primary']:.6f}; "
          f"fixed-142 {score.metrics['macro_f1_fixed_142']:.6f}")


if __name__ == "__main__":
    main()

