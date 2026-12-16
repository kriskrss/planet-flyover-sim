"""Deep merge for series inheritance (Rig v3 F5.3).

A film spec declares extends: series/<name>.yaml. The series file
is the base, the film spec overrides it. Rules:

- Dicts merge key by key, recursively.
- Lists and scalars in the override replace the base value whole.
  A film that wants different cards declares all five cards.
- Neither input is mutated.
- A key set to None in the override deletes it from the result,
  so a film can drop an inherited block on purpose.

JARVIS wires load_spec to deep_merge; this module stays standalone
so tools and tests can use it without the spec schema.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml


def deep_merge(base: Any, override: Any) -> Any:
    """Return base with override applied. Inputs are not mutated."""
    if isinstance(base, dict) and isinstance(override, dict):
        out = {k: copy.deepcopy(v) for k, v in base.items()}
        for key, value in override.items():
            if value is None:
                out.pop(key, None)
            elif key in out:
                out[key] = deep_merge(out[key], value)
            else:
                out[key] = copy.deepcopy(value)
        return out
    return copy.deepcopy(override)


def load_series_base(path: str | Path) -> dict[str, Any]:
    """Load a series base YAML file. Must be a mapping."""
    data = yaml.safe_load(Path(path).read_text())
    if not isinstance(data, dict):
        raise ValueError(f"series base {path} must be a YAML mapping")
    return data


def resolve_extends(spec: dict[str, Any], repo_root: str | Path) -> dict[str, Any]:
    """Merge a spec dict over its extends base, if it declares one.

    The extends key itself is kept in the result so gates and
    telemetry can record which franchise a film belongs to.
    """
    extends = spec.get("extends")
    if not extends:
        return copy.deepcopy(spec)
    base = load_series_base(Path(repo_root) / str(extends))
    if "extends" in base:
        raise ValueError(f"series base {extends} must not itself extend another base")
    return deep_merge(base, spec)
