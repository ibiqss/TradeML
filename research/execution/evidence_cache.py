"""Content-addressed cache for deterministic evidence recomputations.

Report validation, gates and the portfolio test recompute the same pure
results (isolated raw replay, oracle comparison, gate measurement) in separate
processes. Callers key an entry with the material they already authenticate
(plan with every code/input pin, receipt, dependency versions, cited artifact
hashes); this module only stores the computed value under that key.

* Not evidence: entries live in ``.runtime/evidence_cache`` (git-ignored) and
  reports never cite them. Callers still re-authenticate inputs on every use.
* Audit: on a rotating ~1/AUDIT_RATE of lookups per day ``get`` reports a miss,
  the caller recomputes and ``put`` compares against the stored entry; any
  difference raises and marks the entry contradicted (never silently replaced).
* ``TRADEBOTU_EVIDENCE_CACHE=off`` disables lookups (always recompute).
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
from pathlib import Path

AUDIT_RATE = 20
ROOT = Path(__file__).resolve().parents[2]


def dependency_fingerprint() -> dict:
    """Interpreter and numeric-library versions every cached result depends on (part of every key)."""
    import platform
    from importlib.metadata import version
    return dict(python=platform.python_version(), **{name: version(name) for name in ("pandas", "numpy", "backtrader")})


def _directory() -> Path:
    return Path(os.environ.get("TRADEBOTU_EVIDENCE_CACHE_DIR", ROOT / ".runtime" / "evidence_cache"))


def _canonical(value) -> str | None:
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError):
        return None  # not plain JSON: never cached


def _path(kind: str, key: str) -> Path:
    if not kind.replace("_", "").isalnum() or len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
        raise ValueError("evidence cache requires a plain kind and a sha256 hex key")
    return _directory() / kind / f"{key}.json"


def audit_due(kind: str, key: str, today: _dt.date | None = None) -> bool:
    day = (today or _dt.date.today()).isoformat()
    return int(hashlib.sha256(f"{kind}:{key}:{day}".encode()).hexdigest(), 16) % AUDIT_RATE == 0


def _read(path: Path):
    entry = json.loads(path.read_text(encoding="utf-8"))
    text = _canonical(entry.get("value"))
    if entry.get("contradicted") or text is None or hashlib.sha256(text.encode()).hexdigest() != entry.get("value_sha256"):
        raise ValueError(f"evidence cache entry is contradicted or corrupt: {path}")
    return entry["value"]


def get(kind: str, key: str):
    """Cached value, or None when absent, disabled, or selected for today's audit recomputation."""
    if os.environ.get("TRADEBOTU_EVIDENCE_CACHE") == "off":
        return None
    path = _path(kind, key)
    if not path.exists() or audit_due(kind, key):
        return None
    return _read(path)


def put(kind: str, key: str, value) -> None:
    """Store a freshly computed value; an existing entry must be identical (audit)."""
    text = _canonical(value)
    if text is None:
        return
    path = _path(kind, key)
    digest = hashlib.sha256(text.encode()).hexdigest()
    if path.exists():
        entry = json.loads(path.read_text(encoding="utf-8"))
        if entry.get("value_sha256") == digest and not entry.get("contradicted"):
            return
        entry["contradicted"] = dict(recomputed_sha256=digest, at=_dt.datetime.now(_dt.timezone.utc).isoformat())
        path.write_text(json.dumps(entry), encoding="utf-8")
        raise ValueError(f"evidence cache contradicted by recomputation ({kind} {key}); investigate before reuse")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(dict(kind=kind, key=key, value_sha256=digest, value=value),
                                    sort_keys=True, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)
