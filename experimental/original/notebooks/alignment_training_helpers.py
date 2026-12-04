"""Scientific definitions extracted from the original alignment sweep notebook. The historical driver supplies their runtime namespace."""

from __future__ import annotations

from robust_mm.config.loader import config_fingerprint, load_experiment_config

from robust_mm.config.paths import ensure_writable_directories, resolve_paths

from robust_mm.encoders.cache import (
    EmbeddingCacheKey,
    concatenate_embedding_shards,
    validate_cache_metadata,
)

from robust_mm.evaluation.alignment import (
    build_cka_membership,
    compute_bidirectional_retrieval,
    compute_cosine_gap,
    compute_linear_cka,
)

from robust_mm.evaluation.task_metrics import evaluate_fashion

from robust_mm.losses.contrastive import InfoNCEConfig, SymmetricInfoNCELoss

from robust_mm.models.early_fusion import EarlyFusionClassifier, load_early_fusion_config

from robust_mm.training.checkpoints import (
    CheckpointIdentity,
    load_training_checkpoint,
    save_training_checkpoint,
)

from robust_mm.training.roles import load_training_role_manifest

from robust_mm.training.run_registry import RunContext, create_or_open_run

from robust_mm.training.trainer import (
    CheckpointAwareTrainer,
    DeterministicDropLastBatchPolicy,
    EpochBatchPlan,
    EpochBatchRequest,
    TrainerTaskContract,
    TrainingBatch,
)

DATASETS = ("fashion", "mmimdb", "n24news")

SEEDS = (17, 23, 42)

LAMBDAS = (0.0, 0.01, 0.1, 0.3, 1.0)

BATCH_SIZE = 256

BATCH_PROTOCOL = "packet054-matched-batches-v1"

PACKET052_CONTRACT_SHA256 = "d83406dbae5637e3e3ef591fed6fe1bf8ebaf54492be9b15b27c198ae2ee1037"

INFONCE_SOURCE_SHA256 = "fab0f3f6d9f9e42e788157b5561e419537e87b75051ec8bd379cf75a4023a7de"

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def atomic_json(path: Path, payload: dict) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)

def canonical_digest(value) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()

def deterministic_epoch_order(
    sample_ids: tuple[str, ...],
    *,
    dataset: str,
    role_manifest_sha256: str,
    seed: int,
    epoch: int,
) -> tuple[str, ...]:
    prefix = f"{BATCH_PROTOCOL}|{dataset}|{role_manifest_sha256}|{seed}|{epoch}|"
    return tuple(sorted(sample_ids, key=lambda sample_id: hashlib.sha256((prefix + sample_id).encode("utf-8")).digest()))

def open_clean_cache(dataset: str, modality: str, split: str):
    digest = PRODUCTION[dataset]["summary_row"]["cache_digests"][modality][split]
    cache_dir = PROJECT_ROOT / "cache" / "embeddings" / dataset / digest
    manifest = json.loads((cache_dir / "manifest.json").read_text(encoding="utf-8"))
    key = EmbeddingCacheKey(**manifest["identity"])
    cache = validate_cache_metadata(cache_dir, key, tuple(manifest["ordered_sample_ids"]))
    complete = concatenate_embedding_shards(cache)
    if not complete.availability_mask.all().item():
        raise ValueError("clean Packet 054 caches must have both modalities available")
    return complete, digest

def processed_target_map(dataset: str, split: str) -> dict[str, object]:
    frame = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / dataset / "metadata.parquet")
    frame = frame.loc[frame["split"] == split]
    if dataset == "fashion":
        return {str(row.sample_id): int(row.label_index) for row in frame.itertuples(index=False)}
    if dataset == "n24news":
        return {str(row.sample_id): int(row.label_id) for row in frame.itertuples(index=False)}
    label_map = json.loads((PROJECT_ROOT / "data" / "processed" / "mmimdb" / "label_map.json").read_text(encoding="utf-8"))
    raw_indices = tuple(label_map["historical_gmu_modeling_projection"]["raw_indices"])
    return {
        str(row.sample_id): tuple(int(row.target_vector[index]) for index in raw_indices)
        for row in frame.itertuples(index=False)
    }

def load_bundle(dataset: str):
    if dataset in _BUNDLE_CACHE:
        return _BUNDLE_CACHE[dataset]
    started = time.perf_counter()
    caches = {"image": {}, "text": {}}
    digests = {"image": {}, "text": {}}
    for modality in caches:
        for split in ("train", "validation"):
            caches[modality][split], digests[modality][split] = open_clean_cache(dataset, modality, split)
    for split in ("train", "validation"):
        if caches["image"][split].sample_ids != caches["text"][split].sample_ids:
            raise ValueError(f"{dataset} clean image/text cache order differs")
    targets = {split: processed_target_map(dataset, split) for split in ("train", "validation")}
    bundle = {
        "dataset": dataset,
        "roles": PRODUCTION[dataset]["roles"],
        "caches": caches,
        "digests": digests,
        "targets": targets,
        "staging_seconds": time.perf_counter() - started,
    }
    _BUNDLE_CACHE[dataset] = bundle
    return bundle

def make_batches(bundle, split: str, ordered_ids: tuple[str, ...], batch_size: int) -> tuple[TrainingBatch, ...]:
    image_cache = bundle["caches"]["image"][split]
    text_cache = bundle["caches"]["text"][split]
    positions = {sample_id: index for index, sample_id in enumerate(image_cache.sample_ids)}
    target_map = bundle["targets"][split]
    batches = []
    for start in range(0, len(ordered_ids), batch_size):
        ids = ordered_ids[start:start + batch_size]
        index = torch.tensor([positions[sample_id] for sample_id in ids], dtype=torch.int64)
        targets = (
            torch.tensor([target_map[sample_id] for sample_id in ids], dtype=torch.float32)
            if bundle["dataset"] == "mmimdb"
            else torch.tensor([target_map[sample_id] for sample_id in ids], dtype=torch.int64)
        )
        batches.append(TrainingBatch(
            sample_ids=ids,
            model_inputs={
                "image_features": image_cache.embeddings.index_select(0, index),
                "text_features": text_cache.embeddings.index_select(0, index),
                "availability_mask": torch.ones((len(ids), 2), dtype=torch.bool),
            },
            targets=targets,
        ))
    return tuple(batches)

def provider_for(bundle):
    role_ids = tuple(
        assignment.sample_id
        for assignment in bundle["roles"].assignments
        if assignment.role == "head_fit"
    )
    def provider(request: EpochBatchRequest) -> EpochBatchPlan:
        ordered = deterministic_epoch_order(
            role_ids,
            dataset=request.dataset_id,
            role_manifest_sha256=request.role_manifest_sha256,
            seed=request.experimental_seed,
            epoch=request.epoch,
        )
        consumed = len(ordered) // BATCH_SIZE * BATCH_SIZE
        return EpochBatchPlan(
            ordered_role_sample_ids=ordered,
            batches=make_batches(bundle, "train", ordered[:consumed], BATCH_SIZE),
        )
    return provider

def auxiliary_identity(config) -> dict[str, object]:
    return {
        "name": "packet052_symmetric_current_batch_infonce",
        "implementation": "src/robust_mm/losses/contrastive.py",
        "implementation_sha256": INFONCE_SOURCE_SHA256,
        "packet052_contract_sha256": PACKET052_CONTRACT_SHA256,
        "temperature": 0.07,
        "effective_batch_size": BATCH_SIZE,
        "queue": False,
        "memory_bank": False,
        "alignment_lambda": float(config.alignment_lambda),
    }

def architecture_metadata(model, config) -> dict[str, object]:
    metadata = dict(model.checkpoint_metadata())
    metadata["packet054_matched_control"] = True
    metadata["alignment_lambda"] = float(config.alignment_lambda)
    return metadata

def config_path(dataset: str, seed: int, alignment_lambda: float) -> Path:
    return next(
        path for path, config in zip(CONFIG_PATHS, CONFIGS, strict=True)
        if config.dataset == dataset and config.seed == seed and config.alignment_lambda == alignment_lambda
    )
