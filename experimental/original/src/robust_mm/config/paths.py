"""Logical path resolution with explicit, environment and repository roots."""

from dataclasses import dataclass
import os
from pathlib import Path


_REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
_PROJECT_ROOT_ENVIRONMENT_VARIABLE = "ROBUST_MM_PROJECT_ROOT"
_WRITABLE_PATH_FIELDS = (
    "processed_data",
    "generated_data",
    "research_data",
    "manifests",
    "cache",
    "checkpoints",
    "results",
    "figures",
    "tables",
    "thesis",
)


@dataclass(frozen=True, slots=True)
class ProjectPaths:
    """Logical project locations shared by local and Colab workflows."""

    project_root: Path
    raw_data: Path
    processed_data: Path
    generated_data: Path
    research_data: Path
    manifests: Path
    cache: Path
    checkpoints: Path
    results: Path
    figures: Path
    tables: Path
    thesis: Path


def _from_root(project_root: Path) -> ProjectPaths:
    return ProjectPaths(
        project_root=project_root,
        raw_data=project_root / "data" / "raw",
        processed_data=project_root / "data" / "processed",
        generated_data=project_root / "data" / "generated",
        research_data=project_root / "research_data",
        manifests=project_root / "manifests",
        cache=project_root / "cache",
        checkpoints=project_root / "checkpoints",
        results=project_root / "results",
        figures=project_root / "figures",
        tables=project_root / "tables",
        thesis=project_root / "thesis",
    )




def resolve_paths(project_root_override: str | Path | None = None) -> ProjectPaths:
    """Resolve logical paths from explicit, environment, or repository roots."""

    if project_root_override is not None:
        project_root = Path(project_root_override).expanduser().resolve()
    elif environment_root := os.environ.get(_PROJECT_ROOT_ENVIRONMENT_VARIABLE):
        project_root = Path(environment_root).expanduser().resolve()
    else:
        project_root = _REPOSITORY_ROOT
    return _from_root(project_root)


def ensure_writable_directories(paths: ProjectPaths) -> None:
    """Create writable project directories without creating ``data/raw``."""

    if paths != _from_root(paths.project_root):
        raise ValueError("ProjectPaths does not match the canonical project layout")
    if not paths.project_root.is_dir():
        raise FileNotFoundError(f"Project root does not exist: {paths.project_root}")

    for field_name in _WRITABLE_PATH_FIELDS:
        getattr(paths, field_name).mkdir(parents=True, exist_ok=True)
