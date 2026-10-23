"""tools/ catalog (2026-10-19 audit F6): which scripts the running system and the research core need, by import graph. Deletes nothing.

Classes: PRODUCTION (deployed to the server or imported by a deployed script), CORE (tools/research_core.py and what it imports),
TESTED (imported by a test), AUDIT (written or used by the 2026-10-19 audit), STUDY (has a PLAN / RESULTS reference under analysis/reports),
OTHER (none of the above: older exploration). Output: analysis/reports/audit_20261019/TOOLS_CATALOG.md.
Usage: python tools/catalog_tools.py
"""
from __future__ import annotations

import ast
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
DEPLOYED = ("crowd_paper", "crowd_paper_legs", "crowd_paper_ext", "crowd_paper_runner", "k2c4_paper", "k2c4_core", "k2c4_features", "crowd_live",
            "live_vs_paper", "state_backup", "ops_health")
AUDIT = ("data_integrity_audit", "gate_power_core", "gate_audit", "gate_reeval", "in_long_null", "ledger_reeval", "ledger_contrib", "record_deployment",
         "catalog_tools", "k2c4_features_parity")


def imports(name):
    try:
        tree = ast.parse((TOOLS / f"{name}.py").read_text(encoding="utf-8"))
    except (SyntaxError, UnicodeDecodeError, FileNotFoundError):
        return set()
    out = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            out |= {a.name.split(".")[0] for a in n.names}
        elif isinstance(n, ast.ImportFrom) and n.module:
            out.add(n.module.split(".")[0])
    return {m for m in out if (TOOLS / f"{m}.py").exists()}


def closure(seeds):
    seen, todo = set(), list(seeds)
    while todo:
        m = todo.pop()
        if m in seen:
            continue
        seen.add(m)
        todo += list(imports(m) - seen)
    return seen


def main():
    names = sorted(p.stem for p in TOOLS.glob("*.py"))
    prod = closure(DEPLOYED)
    core = closure(["research_core"])
    tested = set()
    for t in (ROOT / "tests").glob("*.py"):
        txt = t.read_text(encoding="utf-8", errors="ignore")
        tested |= {n for n in names if re.search(rf"\b(import|from)\s+{n}\b", txt)}
    tested = closure(tested) & set(names)
    reports = " ".join(p.read_text(encoding="utf-8", errors="ignore") for p in (ROOT / "analysis/reports").rglob("*.md"))
    studied = {n for n in names if f"{n}.py" in reports}
    audit = closure(AUDIT) & set(names)
    last = {}
    log = subprocess.run(["git", "-C", str(ROOT), "log", "--format=%ad", "--date=short", "--name-only", "--", "tools"], capture_output=True, text=True).stdout
    date = None
    for line in log.splitlines():
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", line):
            date = line
        elif line.startswith("tools/") and line.endswith(".py"):
            last.setdefault(Path(line).stem, date)
    rows = []
    for n in names:
        cls = ("PRODUCTION" if n in prod else "CORE" if n in core else "AUDIT" if n in audit else "TESTED" if n in tested
               else "STUDY" if n in studied else "OTHER")
        rows.append((cls, n, last.get(n, "")))
    order = ["PRODUCTION", "CORE", "AUDIT", "TESTED", "STUDY", "OTHER"]
    counts = {c: sum(r[0] == c for r in rows) for c in order}
    lines = ["# tools/ kataloğu (otomatik, `tools/catalog_tools.py`)", "",
             "Sınıflar: PRODUCTION = sunucuya giden ya da onların import ettiği; CORE = research_core ve bağımlılıkları; AUDIT = 2026-10-19 denetim araçları;",
             "TESTED = testlerin kullandığı; STUDY = analysis/reports altında bir PLAN / RESULTS'ta adı geçen (kanıtı yeniden üretmek için gerekli);",
             "OTHER = hiçbiri (eski keşif). Hiçbir dosya silinmedi; OTHER'ın arşive taşınması kullanıcı kararıdır.", "",
             "| sınıf | sayı |", "|---|---|"] + [f"| {c} | {counts[c]} |" for c in order] + ["", "| sınıf | araç | son değişiklik |", "|---|---|---|"]
    lines += [f"| {c} | `{n}` | {d} |" for c, n, d in sorted(rows, key=lambda r: (order.index(r[0]), r[1]))]
    out = ROOT / "analysis/reports/audit_20261019/TOOLS_CATALOG.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(counts)


if __name__ == "__main__":
    main()
