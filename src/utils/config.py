"""YAML configuration loading with simple inheritance (``_base_``) and env-var path overrides."""

from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]

_ENV_OVERRIDES = {
    "PGX_DATA_ROOT": ("paths", "data_root"),
    "PGX_CACHE_DIR": ("paths", "cache_dir"),
    "PGX_RESULTS_DIR": ("paths", "results_dir"),
    "PGX_REPORTS_DIR": ("paths", "reports_dir"),
    "PGX_IMAGES_DIR": ("paths", "images_dir"),  # relative to data_root; set when the archive layout differs
}


class Config(dict):
    """A dict with attribute access for nested keys (read-only convenience)."""

    def __getattr__(self, key: str) -> Any:
        try:
            value = self[key]
        except KeyError as exc:  # pragma: no cover - attribute errors are programming errors
            raise AttributeError(f"Config has no key '{key}'") from exc
        return Config(value) if isinstance(value, dict) and not isinstance(value, Config) else value

    def get_path(self, key: str) -> Path:
        """Resolve ``paths.<key>`` relative to the repository root unless absolute."""
        raw = Path(self["paths"][key])
        return raw if raw.is_absolute() else REPO_ROOT / raw

    def to_dict(self) -> dict[str, Any]:
        return json.loads(json.dumps(self))

    def sha256(self) -> str:
        return hashlib.sha256(json.dumps(self, sort_keys=True).encode()).hexdigest()


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _load_yaml(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    base_name = data.pop("_base_", None)
    if base_name:
        data = _deep_merge(_load_yaml(path.parent / base_name), data)
    return data


def load_config(path: str | Path, overrides: dict[str, Any] | None = None) -> Config:
    """Load a YAML config, apply ``_base_`` inheritance, env-var path overrides and explicit overrides."""
    path = Path(path)
    if not path.is_absolute():
        path = REPO_ROOT / path
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    data = _load_yaml(path)
    for env, (section, key) in _ENV_OVERRIDES.items():
        if os.environ.get(env):
            data.setdefault(section, {})[key] = os.environ[env]
    if overrides:
        data = _deep_merge(data, overrides)
    data["_config_file"] = str(path)
    return Config(data)
