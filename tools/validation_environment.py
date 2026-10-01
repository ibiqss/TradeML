"""Preflight the optional research-validation engine environment.

The research gate distinguishes three different things:

* the in-repository arithmetic replay (always available),
* an external VectorBT replay, and
* an external Backtrader replay.

This command is intentionally read-only.  It does not install packages and it
does not turn a missing engine into a PASS.  Use ``requirements-validation.txt``
with the deployment/research environment to install the missing dependencies.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import json
import platform
import sys
from datetime import datetime, timezone
from typing import Any


REQUIRED = {
    "vectorbt": "vectorbt",
    "backtrader": "backtrader",
    "scikit_learn": "sklearn",
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _version(distribution: str) -> str | None:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def build_report() -> dict[str, Any]:
    packages: dict[str, dict[str, Any]] = {}
    for distribution, module_name in REQUIRED.items():
        version = _version(distribution)
        import_ok = False
        error: str | None = None
        try:
            importlib.import_module(module_name)
            import_ok = True
        except Exception as exc:  # import can fail despite a distribution existing
            error = f"{type(exc).__name__}: {exc}"
        packages[distribution] = {
            "distribution": distribution,
            "module": module_name,
            "version": version,
            "installed": version is not None,
            "import_ok": import_ok,
            "error": error,
        }
    missing = [name for name, item in packages.items() if not item["import_ok"]]
    engine_missing = [name for name in ("vectorbt", "backtrader") if not packages[name]["import_ok"]]
    model_missing = ["scikit_learn"] if not packages["scikit_learn"]["import_ok"] else []
    return {
        "schema_version": "validation_environment_v1",
        "generated_at": _now(),
        "python": {"version": platform.python_version(), "executable": sys.executable},
        "packages": packages,
        "required_external_engines": ["vectorbt", "backtrader"],
        "research_model_dependency": "scikit_learn",
        "external_engine_gate": "PASS" if not engine_missing else "BLOCKED_DEPENDENCY",
        "research_model_gate": "PASS" if not model_missing else "BLOCKED_DEPENDENCY",
        "missing_external_engines": engine_missing,
        "missing_research_dependencies": model_missing,
        "missing_or_broken": missing,
        "install_hint": "python -m pip install -r requirements-validation.txt",
        "read_only": True,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="print machine-readable JSON")
    args = parser.parse_args()
    report = build_report()
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(f"external_engine_gate={report['external_engine_gate']}")
        for name, item in report["packages"].items():
            print(f"{name}: {'PASS' if item['import_ok'] else 'BLOCKED'} version={item['version'] or '—'}")
        print(f"research_model_gate={report['research_model_gate']}")
        if report["missing_or_broken"]:
            print(report["install_hint"])
    return 0 if report["external_engine_gate"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
