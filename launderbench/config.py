"""Pipeline configuration (``configs/launderbench.yaml``) with dotted overrides."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "launderbench.yaml"


class Config(dict):
    """A nested dict with attribute access and dotted ``get``."""

    def __getattr__(self, key: str) -> Any:
        try:
            value = self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc
        return Config(value) if isinstance(value, dict) and not isinstance(value, Config) else value

    def dotted(self, key: str, default: Any = None) -> Any:
        node: Any = self
        for part in key.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def path(self, key: str) -> Path:
        """Resolve a ``paths.*`` entry against the repository root."""
        value = Path(self["paths"][key])
        return value if value.is_absolute() else ROOT / value


def _parse(value: str) -> Any:
    return yaml.safe_load(value)


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> Config:
    data = yaml.safe_load(Path(path or DEFAULT_CONFIG).read_text())
    data = copy.deepcopy(data)
    for item in overrides or []:
        key, _, raw = item.partition("=")
        node = data
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = _parse(raw)
    return Config(data)
