#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Extract comparable summary metrics from discovery log files."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


GEN_RE = re.compile(
    r"Gen\s+(?P<gen>\d+)/(?:\s*)?(?P<total>\d+).*?"
    r"Best:\s+(?P<label>[^|]+)\|\s*"
    r"Score:\s*(?P<score>[-+]?\d+(?:\.\d+)?)\s*\|\s*"
    r"PnL:\s*(?P<pnl>[-+]?\d+(?:\.\d+)?)%\s*\|\s*"
    r"Sharpe:\s*(?P<sharpe>[-+]?\d+(?:\.\d+)?)\s*\|\s*"
    r"WR:\s*(?P<wr>[-+]?\d+(?:\.\d+)?)%"
)


def summarize(log_path: Path) -> dict:
    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    rows: list[dict] = []

    for line in lines:
        m = GEN_RE.search(line)
        if not m:
            continue
        rows.append(
            {
                "generation": int(m.group("gen")),
                "total_generations": int(m.group("total")),
                "label": m.group("label").strip(),
                "score": float(m.group("score")),
                "pnl_pct": float(m.group("pnl")),
                "sharpe": float(m.group("sharpe")),
                "win_rate": float(m.group("wr")),
            }
        )

    best = None
    if rows:
        best = max(rows, key=lambda r: (r["score"], r["pnl_pct"], r["sharpe"]))

    return {
        "log_path": str(log_path),
        "generations_seen": len(rows),
        "last_generation": rows[-1]["generation"] if rows else 0,
        "last_total_generations": rows[-1]["total_generations"] if rows else 0,
        "best": best,
        "latest": rows[-1] if rows else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize discovery log")
    parser.add_argument("log_path", type=Path)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    summary = summarize(args.log_path)
    if args.out is None:
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(str(args.out))


if __name__ == "__main__":
    main()
