"""Configuration loading and path resolution with profile inheritance."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PACKAGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_ROOT.parent.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "default.yaml"


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML configuration, resolving optional `inherits:` relative to configs/."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not path.is_absolute():
        path = REPO_ROOT / path
    with path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}

    parent_ref = cfg.pop("inherits", None)
    if parent_ref:
        parent_path = path.parent / parent_ref
        parent_cfg = load_config(parent_path)
        cfg = _deep_merge(parent_cfg, cfg)
    return cfg


def resolve_path(relative_or_abs: str | Path, base: Path | None = None) -> Path:
    """Resolve a path relative to the repository root unless already absolute."""
    p = Path(relative_or_abs)
    if p.is_absolute():
        return p
    return (base or REPO_ROOT) / p
