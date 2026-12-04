"""Read-only scientific input gate for the Fashion seed-101 joint producer."""
import csv
import hashlib
import importlib.metadata
import io
import json
import math
import os
import platform
import sys
from pathlib import Path


NAMESPACE = Path("results/supervisor_revisions/2026-11-20/d3_fashion_producer_qualification_v2")
PRODUCER = "results/final_seed_producers/packet059b_production.py"
METADATA = "data/processed/fashion/metadata.parquet"
CONFIG = "configs/models/late_fusion.yaml"
ROLE = "results/runs/role_manifests/fashion_production_roles_v1.json"
CONTRACT_SHA256 = "b78a5456fb3bb0f642bcf37c5d3354d34026ac4692198950b330fec411777aac"
SHAPES = {f"{branch}.{layer}.{kind}": ([out_dim, in_dim] if kind == "weight" else [out_dim])
          for branch, width in (("image_head", 2048), ("text_head", 768))
          for layer, out_dim, in_dim in (("projection", 256, width), ("classifier", 142, 256))
          for kind in ("weight", "bias")}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked(path, pin):
    require(sha(path) == pin, f"File digest mismatch: {path}")


def digest(value):
    payload = json.dumps(value, ensure_ascii=True, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def order_digest(ids):
    return hashlib.sha256("".join(item + "\n" for item in ids).encode()).hexdigest()


def tensor_hash(t):
    return hashlib.sha256(memoryview(t.detach().cpu().contiguous().numpy()).cast("B")).hexdigest()


def load_original(project):
    sys.path[:0] = [str(project / "src"), str(project)]
    from results.final_seed_producers import packet059b_production as producer
    from robust_mm.evaluation import task_metrics
    require(Path(producer.__file__).resolve() == project / PRODUCER, "wrong producer source")
    return producer, producer._runtime_modules(), task_metrics


def source_modules(project):
    modules = {}
    for name, mod in list(sys.modules.items()):
        if name == "robust_mm" or name.startswith("robust_mm."):
            path = Path(mod.__file__).resolve()
            require(path.is_relative_to(project / "src"), f"Unbound import: {name}")
            modules[name] = path.relative_to(project).as_posix()
    return modules


def independent_initialization(torch):
    hashes = {}
    for branch, width in (("image_head", 2048), ("text_head", 768)):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(101)
            for layer, size_in, size_out in (("projection", width, 256), ("classifier", 256, 142)):
                linear = torch.nn.Linear(size_in, size_out, device="cpu", dtype=torch.float32)
                for key, value in linear.state_dict().items():
                    hashes[f"{branch}.{layer}.{key}"] = tensor_hash(value)
    return hashes


def verify_tensors(torch, state, expected, device="cpu"):
    require(isinstance(state, dict) and set(state) == set(expected) == set(SHAPES), "Initialization tensor key set")
    observed = {}
    for name, tensor in state.items():
        require(isinstance(tensor, torch.Tensor) and tensor.dtype == torch.float32 and list(tensor.shape) == SHAPES[name]
                and tensor.device.type == device and tensor.layout == torch.strided, "Initialization dtype, shape or device: " + name)
        require(torch.isfinite(tensor).all().item(), "Nonfinite initialization: " + name)
        observed[name] = tensor_hash(tensor)
        require(observed[name] == expected[name], "Initialization fingerprint: " + name)
    return observed


def load_tensor_artifact(torch, path, size, sha256, expected):
    payload = path.read_bytes()
    require(len(payload) == size and hashlib.sha256(payload).hexdigest() == sha256, "Initialization artifact bytes")
    state = torch.load(io.BytesIO(payload), weights_only=True, map_location="cpu")
    verify_tensors(torch, state, expected)
    return state


def apply_transfer(torch, model, state, expected, device):
    raw = {name:tensor_hash(t) for name,t in model.named_parameters()}
    # The existing constructor can yield different FP32 bytes on Colab. Only the
    # actual parameters after strict loading and after CUDA transfer are authoritative.
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state(0) if device == "cuda" else None
    result = model.load_state_dict(state, strict=True)
    require(not result.missing_keys and not result.unexpected_keys, "Incomplete strict initialization")
    def check_params(device_type):
        params = dict(model.named_parameters())
        require(set(params) == set(model.state_dict()) and all(p.requires_grad for p in params.values()), "Trainable producer boundary")
        return verify_tensors(torch, params, expected, device_type)
    cpu_hashes = check_params("cpu")
    model.to(device)
    final_hashes = check_params(device)
    require(torch.equal(cpu_rng, torch.get_rng_state()) and
            (cuda_rng is None or torch.equal(cuda_rng, torch.cuda.get_rng_state(0))), "State transfer consumed RNG")
    return dict(raw_constructor_tensors=raw, loaded_cpu_tensors=cpu_hashes, t4_readback_tensors=final_hashes,
                strict_load=True, seed=101, transfer_preserved_rng=True)


def verify_model(project, ns, expected, primary_labels, metrics, device, output, transfer):
    torch = ns["torch"]
    cfg = ns["load_late_fusion_config"](project / CONFIG, dataset_id="fashion")
    task = ns["TrainerTaskContract"].for_dataset("fashion")
    require(cfg.output_dimension == task.output_dimension == 142 and cfg.label_space_identity == task.label_space_identity,
            "Fashion output contract")
    state = load_tensor_artifact(torch, output / transfer["path"], transfer["size_bytes"], transfer["sha256"], expected)
    model = ns["AvailabilityAwareLateFusion"](cfg, seed=101)
    receipt = apply_transfer(torch, model, state, expected, device)
    receipt.update(artifact_sha256=transfer["sha256"], artifact_bytes=transfer["size_bytes"])
    with torch.no_grad():
        # Exercise both complete branch pathways on a synthetic batch. The original
        # producer computes a stable log mixture without a probability floor.
        x = torch.linspace(-1, 1, 4096, device=device).reshape(2, 2048)
        y = torch.linspace(1, -1, 1536, device=device).reshape(2, 768)
        mask = torch.ones(2, 2, dtype=torch.bool, device=device)
        out = model(x, y, availability_mask=mask)
        image = model.image_head.classifier(model.image_head.projection(x))
        text = model.text_head.classifier(model.text_head.projection(y))
        truth = (image.double().softmax(1) + text.double().softmax(1)) / 2
        require(out.logits.dtype == torch.float32 and torch.equal(out.image_logits, image) and torch.equal(out.text_logits, text)
                and torch.equal(out.weights, mask.float() / 2), "Original forward branch or dtype")
        torch.testing.assert_close(out.logits.double(), truth.log(), rtol=1e-6, atol=1e-6)
        a = torch.zeros(2, 142, device=device)
        a[:, 1] = -1200
        prob, _, _, stable_logits = model._multiclass_fusion(a, a, mask.float() / 2)
        require(bool((prob[:, 1] == 0).all()) and bool((stable_logits[:, 1] < -1200).all()), "Probability floor in Late producer")
        targets = torch.tensor([2, 7], device=device)
        loss = task.loss(out.logits, targets)
        torch.testing.assert_close(loss.double(), -truth[[0, 1], [2, 7]].log().mean(), rtol=1e-6, atol=1e-6)
        # One class is correctly predicted. The second row predicts an unsupported
        # class, which exercises the full 142-way argmax and fixed denominator.
        excluded = next(i for i in range(142) if i not in primary_labels)
        probe = torch.zeros(2, 142)
        probe[0, primary_labels[0]] = probe[1, excluded] = 3
        result = metrics.evaluate_fashion(probe.numpy(), list(primary_labels[:2]), sample_ids=["a", "b"], split="validation")
        require(tuple(result.primary_label_indices) == tuple(primary_labels) and
                math.isclose(result.metrics[result.primary_metric_name], 1/132), "Original validation metric contract")
    return model, receipt


def split_targets(ns, project, split):
    rows = ns["pq"].read_table(project / METADATA, columns=["sample_id", "split", "label_index"],
                               filters=[("split", "=", split)]).to_pylist()
    values = {r["sample_id"]: r["label_index"] for r in rows}
    require(len(values) == len(rows) and all(r["split"] == split and type(r["label_index"]) is int
            and 0 <= r["label_index"] < 142 for r in rows), "Invalid processed targets")
    return values


def fit_members(output, project, train_ids):
    with (output / "authority/fashion_roles.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    original = {r["sample_id"]:r["role"] for r in read(project / ROLE)["assignments"]}
    required = {"producer":"head_fit", "fusion_increment":"head_fit", "calibration":"temperature_fit", "fusion_small":"gate_fit"}
    all_ids = [r["sample_id"] for r in rows]
    require(len(set(all_ids)) == len(all_ids) == 31997 and set(all_ids) == set(train_ids) == set(original), "Outer train roles")
    require(all(original[r["sample_id"]] == required[r["role"]] for r in rows), "Nested role mismatch")
    groups = {key:[r["sample_id"] for r in rows if r["role"] == key] for key in required}
    evidence = read(output / "authority/role_evidence.json")["datasets"]["fashion"]["ordered_id_sets"]
    for key, group in groups.items():
        require(len(group) == evidence[key]["count"] and digest(group) == evidence[key]["sha256"], "Candidate role order: " + key)
    return tuple(groups["producer"])


def check_manifest(root, pin, ids):
    checked(root / "manifest.json", pin["manifest_sha256"])
    manifest = read(root / "manifest.json")
    require(manifest["cache_key"] == pin["key"] and tuple(manifest["ordered_sample_ids"]) == tuple(ids)
            and len(manifest["shards"]) == pin["shards"], "Cache order or key")
    actual = []
    for i, shard in enumerate(manifest["shards"]):
        name = f"shard_{i:05d}.pt"
        require(name == shard["file_name"] and i == shard["index"], "Cache shard sequence")
        path = root / "shards" / name
        require(path.stat().st_size == shard["size_bytes"], "Cache shard size")
        checked(path, shard["sha256"])
        actual.append({"file_name":name, "size_bytes":shard["size_bytes"], "sha256":shard["sha256"]})
    return actual


def data(project, output, producer, ns, contract):
    torch = ns["torch"]
    targets = {s:split_targets(ns, project, s) for s in ("train", "validation")}
    require(not(set(targets["train"]) & set(targets["validation"])), "Overlapping outer memberships")
    used = {"train":fit_members(output, project, targets["train"]), "validation":tuple(targets["validation"])}
    require(sorted(set(targets["validation"].values())) == contract["primary_labels"], "Validation label support")
    result, facts = {}, {}
    for split, rows in targets.items():
        ids = tuple(rows)
        members = used[split]
        labels = [rows[k] for k in members]
        meta = {"used_rows":len(members), "used_order_sha256":order_digest(members),
                "all_order_sha256":order_digest(ids), "all_ordered_labels_sha256":digest(list(rows.values())),
                "used_ordered_labels_sha256":digest(labels)}
        require(meta == contract["memberships"][split], "Fitting/validation membership or labels: " + split)
        pos = {name:i for i,name in enumerate(ids)}
        select = torch.tensor([pos[name] for name in members], dtype=torch.int64)
        views, caches = [], {}
        for mod, width in (("image", 2048), ("text", 768)):
            pin = contract["caches"][split][mod]
            require(pin["key"] == producer.dataset_cache_identity("fashion", mod)[split], "Original cache key")
            root = project / "cache/embeddings/fashion" / pin["key"]
            shards = check_manifest(root, pin, ids)
            cache = producer._open_bound_cache(project, "fashion", mod, split, ids, ns)
            t = cache.embeddings
            require(tuple(cache.sample_ids) == ids and t.shape == (len(ids), width) and t.dtype == torch.float32
                    and bool(cache.availability_mask.all()) and tensor_hash(t) == pin["cache_order_feature_sha256"],
                    "Feature or availability mismatch")
            subset = t.index_select(0, select)
            caches[mod] = dict(pin, actual_shards=shards, used_order_feature_sha256=tensor_hash(subset))
            views.append(subset)
        result[split] = (members, *views, torch.tensor(labels, dtype=torch.int64))
        facts[split] = dict(meta, caches=caches)
    return result, facts


def numerical_environment(ns, contract):
    torch = ns["torch"]
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1 and torch.cuda.current_device() == 0, "One Tesla T4 required")
    facts = dict(python=platform.python_version(), pytorch=str(torch.__version__), cuda_runtime=torch.version.cuda,
                 gpu=torch.cuda.get_device_name(0), cudnn=torch.backends.cudnn.version(), default_dtype=str(torch.get_default_dtype()),
                 float32_matmul_precision=torch.get_float32_matmul_precision(), cuda_matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
                 cudnn_allow_tf32=torch.backends.cudnn.allow_tf32, cudnn_deterministic=torch.backends.cudnn.deterministic,
                 cudnn_benchmark=torch.backends.cudnn.benchmark, deterministic_algorithms=torch.are_deterministic_algorithms_enabled())
    require(facts == contract["numerical_environment"], f"Unapproved numerical runtime: {facts}")
    versions = {k:importlib.metadata.version(k) for k in contract["package_versions"]}
    require(versions == contract["package_versions"], f"Unapproved package versions: {versions}")
    require(not torch.is_autocast_enabled("cuda") and not torch.is_autocast_enabled("cpu"), "Autocast enabled")
    return facts, versions


def prepare(project, output):
    project, output = Path(project).resolve(), Path(output).resolve()
    require(output == project / NAMESPACE == Path(__file__).resolve().parent, "Wrong execution namespace")
    checked(output / "contract.json", CONTRACT_SHA256)
    contract = read(output / "contract.json")
    for base, key in ((project, "project_input_sha256"), (output, "authority_sha256")):
        for rel, h in contract[key].items():
            checked(base / rel, h)
    producer, ns, metrics = load_original(project)
    env, versions = numerical_environment(ns, contract)
    require(tuple(contract["primary_labels"]) == tuple(metrics.FASHION_VALIDATION_PRIMARY_LABELS), "Frozen metric indices")
    model, transfer = verify_model(project, ns, contract["initial_state_tensors"], contract["primary_labels"], metrics, "cuda",
                                   output, contract["initial_tensor_transfer"])
    bundle, facts = data(project, output, producer, ns, contract)
    loaded = source_modules(project)
    for mod, rel in loaded.items():
        require(contract["import_source_paths"].get(mod) == rel, "Unexpected imported project code: " + mod)
    for mod in ("robust_mm.models.late_fusion", "robust_mm.models.unimodal", "robust_mm.encoders.cache",
                "robust_mm.evaluation.task_metrics", "robust_mm.training.trainer"):
        require(mod in loaded, "Missing bound import: " + mod)
    stable = dict(status="PASS", contract_sha256=CONTRACT_SHA256, data=facts, actual_project_imports=loaded,
                  project_input_sha256=contract["project_input_sha256"], authority_sha256=contract["authority_sha256"],
                  implementation_sha256={name:sha(output / name) for name in ("runner.py","control.py","gate.py","build_contract.py","export_initial.py")},
                  environment=env, package_versions=versions, initial_state_tensors=contract["initial_state_tensors"],
                  initial_tensor_transfer=transfer, training_rng_policy="seed 101 for Python, NumPy and torch CPU/CUDA; all four states saved at epoch zero",
                  verified_initial_devices=["cpu","cuda:0"], primary_labels=contract["primary_labels"], held_out_test_accessed=False)
    record = dict(stable, execution_binding_sha256=digest(stable))
    target = output / "preflight.json"
    if target.exists():
        require(read(target) == record, "Prior preflight binding differs")
    else:
        temp = target.with_suffix(".pending")
        with temp.open("wb") as stream:
            stream.write((json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n").encode())
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, target)
    return dict(model=model, **bundle, primary_labels=tuple(contract["primary_labels"]), record=record)
