from __future__ import annotations

import json
from pathlib import Path
from typing import Optional


def project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def active_pointer_path(root: Optional[Path] = None) -> Path:
    base = Path(root) if root is not None else project_root()
    return base / "strategies" / "active" / "active.json"


def legacy_active_path(root: Optional[Path] = None) -> Path:
    base = Path(root) if root is not None else project_root()
    return base / "strategies" / "active.json"


def strategy_file_candidates(
    root: Optional[Path] = None,
    configured_path: Optional[str | Path] = None,
    require_active: bool = True,
) -> list[Path]:
    """Return strategy lookup order for live/tools.

    Active-required mode is strict: only an explicit `active.json` path or the
    canonical pointer path is allowed. Relaxed mode prefers configured path,
    then pointer, then legacy root-level strategy JSON.
    """

    base = Path(root) if root is not None else project_root()
    pointer = active_pointer_path(base)
    legacy = legacy_active_path(base)

    configured_abs: Optional[Path] = None
    if configured_path:
        configured_abs = Path(configured_path)
        if not configured_abs.is_absolute():
            configured_abs = base / configured_abs

    ordered: list[Path] = []

    def _append(path: Optional[Path]) -> None:
        if path is None:
            return
        key = str(path.resolve(strict=False))
        if key not in seen:
            ordered.append(path)
            seen.add(key)

    seen: set[str] = set()

    if require_active:
        if configured_abs is not None:
            if configured_abs.name == "active.json":
                _append(configured_abs)
            else:
                _append(configured_abs.with_name("active.json"))
        else:
            _append(pointer)
    else:
        _append(configured_abs)
        _append(pointer)
        _append(legacy)

    return ordered


def load_strategy_payload(
    path: Path,
    root: Optional[Path] = None,
) -> tuple[dict, Path, Optional[Path]]:
    """Load a strategy file and dereference pointer-style active JSONs.

    Returns:
        (payload, source_path, pointer_path)
        - payload: parsed strategy payload
        - source_path: file that actually contains the strategy schema/combo
        - pointer_path: original pointer file if `path` was a pointer, else None
    """

    base = Path(root) if root is not None else project_root()

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if "active_strategy" in data and "combo" not in data:
        rel = str(data.get("active_strategy", "")).strip()
        if not rel:
            raise ValueError(f"active_strategy missing in {path}")
        target = Path(rel)
        if not target.is_absolute():
            target = base / target
        with open(target, "r", encoding="utf-8") as f:
            return json.load(f), target, path

    return data, path, None
