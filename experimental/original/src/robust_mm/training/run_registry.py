"""Deterministic experiment run identity and artifact-directory creation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
from typing import Mapping
from uuid import uuid4

import yaml

from robust_mm.config.loader import config_fingerprint, load_experiment_config
from robust_mm.config.paths import ProjectPaths
from robust_mm.config.schema import ExperimentConfig


@dataclass(frozen=True, slots=True)
class RunContext:
    """Resolved paths and scientific identity for one experiment run."""

    run_id: str
    run_dir: Path
    checkpoints_dir: Path
    periodic_checkpoints_dir: Path
    config_fingerprint: str
    dataset_manifest_sha256: str
    corruption_manifest_sha256: str | None
    role_manifest_sha256: str | None = None


_PACKET047B_CACHE_PLAN_SCHEMA = {"name": "packet047b_cache_plan", "version": 1}


def packet047b_cache_plan_stable_projection(
    manifest: Mapping[str, object],
) -> dict[str, object]:
    """Return the scientific identity projection for a Packet 047B cache plan.

    ``created`` reports whether an immutable condition manifest happened to be
    written during one invocation.  It is operational state, not scientific
    identity, and therefore must not affect cache-plan identity or resumability.
    """

    if manifest.get("schema") != _PACKET047B_CACHE_PLAN_SCHEMA:
        raise ValueError("manifest is not a Packet 047B cache plan")
    pools = manifest.get("pool_manifests")
    if not isinstance(pools, list) or not all(
        isinstance(pool, dict) for pool in pools
    ):
        raise ValueError("Packet 047B cache plan has malformed pool_manifests")
    projection = dict(manifest)
    projection.pop("cache_plan_identity_sha256", None)
    stable_pools = []
    for pool in pools:
        stable_pool = dict(pool)
        stable_pool.pop("created", None)
        stable_pools.append(stable_pool)
    projection["pool_manifests"] = stable_pools
    return projection


def _packet047b_cache_plans_compatible(
    stored: Mapping[str, object], expected: Mapping[str, object]
) -> bool:
    if (
        stored.get("schema") != _PACKET047B_CACHE_PLAN_SCHEMA
        or expected.get("schema") != _PACKET047B_CACHE_PLAN_SCHEMA
    ):
        return False
    try:
        return packet047b_cache_plan_stable_projection(
            stored
        ) == packet047b_cache_plan_stable_projection(expected)
    except ValueError:
        return False


def _slug(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.strip().lower()).strip("-")
    return slug or "unnamed"


def _lambda_token(value: float) -> str:
    return format(value, "g").replace(".", "p")


def _run_prefix(config: ExperimentConfig) -> str:
    return "__".join(
        (
            _slug(config.dataset),
            _slug(config.model_name),
            _slug(config.training_regime),
            f"lambda-{_lambda_token(config.alignment_lambda or 0.0)}",
            f"seed-{config.seed}",
        )
    )


def _run_id(config: ExperimentConfig, fingerprint: str) -> str:
    return f"{_run_prefix(config)}__cfg-{fingerprint[:12]}"


def _atomic_write(path: Path, payload: bytes) -> None:
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as output:
            output.write(payload)
            output.flush()
            os.fsync(output.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _environment_text() -> str:
    packages = (
        "torch",
        "torchvision",
        "transformers",
        "numpy",
        "PyYAML",
        "plotly",
        "matplotlib",
        "kaleido",
    )
    lines = [
        f"python={platform.python_version()}",
        f"implementation={platform.python_implementation()}",
        f"platform={platform.platform()}",
    ]
    for package in packages:
        try:
            version = metadata.version(package)
        except metadata.PackageNotFoundError:
            version = "NOT_INSTALLED"
        lines.append(f"{package}={version}")
    return "\n".join(lines) + "\n"


def _git_commit(project_root: Path) -> str:
    try:
        result = subprocess.run(
            ["git", "-C", str(project_root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except (OSError, subprocess.CalledProcessError):
        return "UNAVAILABLE\n"
    commit = result.stdout.strip()
    return (commit or "UNAVAILABLE") + "\n"


def _manifest_source(project_root: Path, relative_path: str) -> Path:
    root = project_root.resolve()
    source = root.joinpath(*relative_path.split("/")).resolve()
    try:
        source.relative_to(root)
    except ValueError as error:
        raise ValueError(
            f"Manifest resolves outside the project root: {relative_path}"
        ) from error
    return source


def _dataset_manifest_record(project_root: Path, relative_path: str) -> bytes:
    source = _manifest_source(project_root, relative_path)
    payload = source.read_bytes()
    record = {
        "source_path": relative_path,
        "sha256": sha256(payload).hexdigest(),
        "size_bytes": len(payload),
    }
    return (
        json.dumps(record, sort_keys=True, indent=2, ensure_ascii=True) + "\n"
    ).encode("utf-8")


def _json_manifest_payload(project_root: Path, relative_path: str) -> bytes:
    source = _manifest_source(project_root, relative_path)
    payload = source.read_bytes()
    try:
        parsed = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Manifest is not valid UTF-8 JSON: {source}") from error
    return (
        json.dumps(parsed, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        + "\n"
    ).encode("utf-8")


def _assert_dataset_manifest_compatible(
    config: ExperimentConfig,
    paths: ProjectPaths,
    run_dir: Path,
) -> None:
    stored_path = run_dir / "dataset_manifest.json"
    try:
        stored = json.loads(stored_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RuntimeError(
            f"Stored dataset manifest provenance is missing or malformed: {stored_path}"
        ) from error
    expected = json.loads(
        _dataset_manifest_record(paths.project_root, config.split_manifest).decode(
            "utf-8"
        )
    )
    if stored != expected:
        raise ValueError(
            "Stored dataset manifest provenance changed or is incompatible: "
            f"expected {expected}, found {stored}"
        )


def _assert_corruption_manifest_compatible(
    config: ExperimentConfig,
    paths: ProjectPaths,
    run_dir: Path,
) -> None:
    stored_path = run_dir / "corruption_manifest.json"
    if config.corruption_manifest is None:
        if stored_path.exists():
            raise ValueError(
                "Stored corruption manifest is incompatible with a configuration "
                "that does not supply one"
            )
        return
    try:
        stored = json.loads(stored_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RuntimeError(
            f"Stored corruption manifest is missing or malformed: {stored_path}"
        ) from error
    expected = json.loads(
        _json_manifest_payload(
            paths.project_root, config.corruption_manifest
        ).decode("utf-8")
    )
    if stored != expected and not _packet047b_cache_plans_compatible(
        stored, expected
    ):
        raise ValueError(
            "Stored corruption manifest content changed or is incompatible: "
            f"expected {expected}, found {stored}"
        )


def _role_manifest_payload(
    config: ExperimentConfig, project_root: Path
) -> bytes | None:
    if config.role_manifest is None:
        return None
    payload = _json_manifest_payload(project_root, config.role_manifest)
    observed = sha256(payload).hexdigest()
    if observed != config.role_manifest_sha256:
        raise ValueError(
            "Role manifest SHA-256 changed or is incompatible: expected "
            f"{config.role_manifest_sha256}, found {observed}"
        )
    return payload


def _assert_role_manifest_compatible(
    config: ExperimentConfig,
    paths: ProjectPaths,
    run_dir: Path,
) -> None:
    stored_path = run_dir / "role_manifest.json"
    expected_payload = _role_manifest_payload(config, paths.project_root)
    if expected_payload is None:
        if stored_path.exists():
            raise ValueError(
                "Stored role manifest is incompatible with a configuration "
                "that does not supply one"
            )
        return
    try:
        stored_payload = stored_path.read_bytes()
    except OSError as error:
        raise RuntimeError(
            f"Stored role manifest is missing or unreadable: {stored_path}"
        ) from error
    if stored_payload != expected_payload:
        raise ValueError("Stored role manifest content changed or is incompatible")


def _persist_metadata(
    config: ExperimentConfig,
    paths: ProjectPaths,
    run_dir: Path,
) -> None:
    canonical_config = yaml.safe_dump(
        asdict(config),
        sort_keys=True,
        allow_unicode=False,
    ).encode("utf-8")
    _atomic_write(run_dir / "config.yaml", canonical_config)
    _atomic_write(run_dir / "environment.txt", _environment_text().encode("utf-8"))
    _atomic_write(
        run_dir / "git_commit.txt", _git_commit(paths.project_root).encode("utf-8")
    )
    _atomic_write(run_dir / "seed.txt", f"{config.seed}\n".encode("ascii"))
    _atomic_write(
        run_dir / "dataset_manifest.json",
        _dataset_manifest_record(paths.project_root, config.split_manifest),
    )
    if config.corruption_manifest is not None:
        _atomic_write(
            run_dir / "corruption_manifest.json",
            _json_manifest_payload(paths.project_root, config.corruption_manifest),
        )
    role_payload = _role_manifest_payload(config, paths.project_root)
    if role_payload is not None:
        _atomic_write(run_dir / "role_manifest.json", role_payload)


def _context(
    run_id: str,
    run_dir: Path,
    fingerprint: str,
    *,
    dataset_manifest_sha256: str = "",
    corruption_manifest_sha256: str | None = None,
    role_manifest_sha256: str | None = None,
) -> RunContext:
    checkpoints_dir = run_dir / "checkpoints"
    return RunContext(
        run_id=run_id,
        run_dir=run_dir,
        checkpoints_dir=checkpoints_dir,
        periodic_checkpoints_dir=checkpoints_dir / "periodic",
        config_fingerprint=fingerprint,
        dataset_manifest_sha256=dataset_manifest_sha256,
        corruption_manifest_sha256=corruption_manifest_sha256,
        role_manifest_sha256=role_manifest_sha256,
    )


def _validated_context(run_id: str, run_dir: Path, fingerprint: str) -> RunContext:
    dataset_record = json.loads(
        (run_dir / "dataset_manifest.json").read_text(encoding="utf-8")
    )
    corruption_path = run_dir / "corruption_manifest.json"
    corruption_sha256 = (
        sha256(corruption_path.read_bytes()).hexdigest()
        if corruption_path.is_file()
        else None
    )
    role_path = run_dir / "role_manifest.json"
    role_sha256 = (
        sha256(role_path.read_bytes()).hexdigest() if role_path.is_file() else None
    )
    return _context(
        run_id,
        run_dir,
        fingerprint,
        dataset_manifest_sha256=dataset_record["sha256"],
        corruption_manifest_sha256=corruption_sha256,
        role_manifest_sha256=role_sha256,
    )


def _duplicate_run_error(run_dir: Path) -> FileExistsError:
    return FileExistsError(
        f"Run already exists: {run_dir}. Use resume=True for an intentional "
        "compatible reopen, or change an experiment-defining setting."
    )


def _publish_initialized_run(staging_dir: Path, run_dir: Path) -> None:
    if run_dir.exists():
        raise _duplicate_run_error(run_dir)
    try:
        staging_dir.rename(run_dir)
    except OSError:
        if run_dir.exists():
            raise _duplicate_run_error(run_dir)
        raise


def _assert_complete_run_structure(
    context: RunContext,
    *,
    expect_corruption_manifest: bool,
    expect_role_manifest: bool,
) -> None:
    required_directories = (
        context.checkpoints_dir,
        context.periodic_checkpoints_dir,
    )
    required_files = tuple(
        context.run_dir / name
        for name in (
            "config.yaml",
            "environment.txt",
            "git_commit.txt",
            "seed.txt",
            "dataset_manifest.json",
        )
    )
    if expect_corruption_manifest:
        required_files += (context.run_dir / "corruption_manifest.json",)
    if expect_role_manifest:
        required_files += (context.run_dir / "role_manifest.json",)
    missing = [
        str(path.relative_to(context.run_dir))
        for path in required_directories
        if not path.is_dir()
    ]
    missing.extend(
        str(path.relative_to(context.run_dir))
        for path in required_files
        if not path.is_file()
    )
    if missing:
        raise RuntimeError(
            "Run artifact structure is incomplete: missing " + ", ".join(missing)
        )


def create_or_open_run(
    config: ExperimentConfig,
    paths: ProjectPaths,
    *,
    resume: bool,
) -> RunContext:
    """Create or reopen the deterministic artifact directory for ``config``."""

    if not isinstance(config, ExperimentConfig):
        raise TypeError("config must be an ExperimentConfig")
    if not isinstance(paths, ProjectPaths):
        raise TypeError("paths must be a ProjectPaths")
    if type(resume) is not bool:
        raise TypeError("resume must be a boolean")
    if not paths.project_root.is_dir():
        raise FileNotFoundError(f"Project root does not exist: {paths.project_root}")
    expected_results = paths.project_root / "results"
    if paths.results != expected_results:
        raise ValueError(
            "ProjectPaths.results must use the canonical project layout: "
            f"expected {expected_results}, received {paths.results}"
        )

    fingerprint = config_fingerprint(config)
    run_id = _run_id(config, fingerprint)
    run_dir = paths.results / "runs" / run_id
    context = _context(run_id, run_dir, fingerprint)

    run_dir.parent.mkdir(parents=True, exist_ok=True)
    if resume:
        if not run_dir.is_dir():
            candidates = sorted(
                path
                for path in run_dir.parent.glob(f"{_run_prefix(config)}__cfg-*")
                if path.is_dir()
            )
            if candidates:
                found: list[str] = []
                malformed: list[str] = []
                for candidate in candidates:
                    try:
                        candidate_config = load_experiment_config(
                            candidate / "config.yaml"
                        )
                    except (OSError, ValueError, yaml.YAMLError):
                        malformed.append(candidate.name)
                    else:
                        found.append(config_fingerprint(candidate_config))
                if malformed:
                    raise RuntimeError(
                        "Candidate run metadata is missing or malformed: "
                        + ", ".join(malformed)
                    )
                raise ValueError(
                    "No compatible stored run fingerprint for resume: "
                    f"requested {fingerprint}; found {', '.join(sorted(found))}"
                )
            raise FileNotFoundError(f"Run does not exist for resume: {run_dir}")
        _assert_complete_run_structure(
            context,
            expect_corruption_manifest=config.corruption_manifest is not None,
            expect_role_manifest=config.role_manifest is not None,
        )
        stored_config = load_experiment_config(run_dir / "config.yaml")
        stored_fingerprint = config_fingerprint(stored_config)
        if stored_fingerprint != fingerprint:
            raise ValueError(
                "Stored run configuration fingerprint is incompatible: "
                f"expected {fingerprint}, found {stored_fingerprint}"
            )
        _assert_dataset_manifest_compatible(config, paths, run_dir)
        _assert_corruption_manifest_compatible(config, paths, run_dir)
        _assert_role_manifest_compatible(config, paths, run_dir)
        return _validated_context(run_id, run_dir, fingerprint)

    staging_dir = run_dir.with_name(f".{run_id}.{uuid4().hex}.tmp")
    staging_context = _context(run_id, staging_dir, fingerprint)
    staging_dir.mkdir()
    try:
        staging_context.periodic_checkpoints_dir.mkdir(parents=True)
        _persist_metadata(config, paths, staging_dir)
        _publish_initialized_run(staging_dir, run_dir)
    except BaseException as original_error:
        try:
            shutil.rmtree(staging_dir)
        except OSError as cleanup_error:
            raise RuntimeError(
                f"Run creation failed: {original_error}; incomplete-run cleanup "
                f"also failed: {cleanup_error}"
            ) from original_error
        raise
    return _validated_context(run_id, run_dir, fingerprint)
