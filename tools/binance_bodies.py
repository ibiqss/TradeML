"""Download Binance CMS article bodies (plain text + table rows) for rule-change announcements: collateral ratio updates, margin pair
removals, leverage & margin tier updates. Raw -> data/snapshots/binance_bodies_20261125 (sha256 manifest).
Usage: py tools/binance_bodies.py
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import socket  # noqa: E402
import urllib.error  # noqa: E402
import urllib.request  # noqa: E402

_gai = socket.getaddrinfo
socket.getaddrinfo = lambda host, port, family=0, *a, **k: _gai(host, port, socket.AF_INET, *a, **k)  # IPv6 attempt stalls ~15 s here

from announcements_data import CTX, HDR  # noqa: E402


def get(url, tries=3):
    """Short timeout, few retries: a body that does not come back is recorded as missing instead of stalling the run."""
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=HDR), timeout=8, context=CTX) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            time.sleep(30 if e.code == 429 else 1 + k)  # 429 = rate limit: back off
        except Exception:  # noqa: BLE001
            time.sleep(1 + k)
    raise RuntimeError(url)

OUT = ROOT / "data/snapshots/binance_bodies_20261125"
DETAIL = "https://www.binance.com/bapi/composite/v1/public/cms/article/detail/query?articleCode={code}"
FAMS = {"COLL": r"(?i)collateral ratio", "MDEL": r"(?i)notice of removal of margin trading pairs|margin will delist|will delist .* margin",
        "LEV": r"(?i)leverage\s*(&|and)\s*margin tier"}


def articles():
    rows = {}
    for d in (ROOT / "data/snapshots/announcements_20261125", ROOT / "data/snapshots/binance_cms_20261125"):
        for p in d.glob("*.json"):
            try:
                x = json.loads(p.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                continue
            if isinstance(x, list):
                for a in x:
                    if isinstance(a, dict) and a.get("code") and a.get("title") and a.get("releaseDate"):
                        rows[a["code"]] = dict(code=a["code"], title=a["title"], releaseDate=int(a["releaseDate"]))
    out = []
    for a in rows.values():
        fam = next((f for f, pt in FAMS.items() if re.search(pt, a["title"])), None)
        if fam:
            out.append(dict(a, fam=fam))
    return sorted(out, key=lambda a: a["releaseDate"])


def walk(node, text, tables):
    """Flatten the CMS body tree: paragraphs -> text lines; <table> -> list of rows (list of cell strings)."""
    if isinstance(node, dict):
        if node.get("tag") == "table":
            rows = []
            for tr in _find(node, "tr"):
                rows.append([_text(td).strip() for td in tr.get("child", []) if isinstance(td, dict) and td.get("tag") in ("td", "th")])
            tables.append(rows)
            return
        if node.get("node") == "text":
            text.append(node.get("text", ""))
        for c in node.get("child", []) or []:
            walk(c, text, tables)
        if node.get("tag") in ("p", "li", "h1", "h2", "h3", "br"):
            text.append("\n")


def _find(node, tag):
    out = []
    if isinstance(node, dict):
        if node.get("tag") == tag:
            out.append(node)
        for c in node.get("child", []) or []:
            out += _find(c, tag)
    return out


def _text(node):
    t = []
    walk(node, t, [])
    return re.sub(r"\s+", " ", "".join(t).replace("&nbsp;", " "))


def one(a):
    cp = OUT / "cache" / f"{a['code']}.json"
    if cp.exists():
        return json.loads(cp.read_text(encoding="utf-8"))
    try:
        d = get(DETAIL.format(code=a["code"]))
    except RuntimeError:
        d = None
    body = (d or {}).get("data", {}).get("body") if isinstance(d, dict) else None
    text, tables = [], []
    if body:
        walk(json.loads(body) if isinstance(body, str) else body, text, tables)
    out = dict(a, text=re.sub(r"[ \t]+", " ", "".join(text).replace("&nbsp;", " ")), tables=tables, ok=body is not None)
    if body is not None:
        cp.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    return out


def main():
    (OUT / "cache").mkdir(parents=True, exist_ok=True)
    arts = articles()
    print({f: sum(a["fam"] == f for a in arts) for f in FAMS}, flush=True)
    res = []
    with ThreadPoolExecutor(2) as ex:
        for i, r in enumerate(ex.map(one, arts)):
            res.append(r)
            if i % 25 == 0:
                print(i, len(arts), "missing so far", sum(not x.get("ok", True) for x in res), flush=True)
    p = OUT / "bodies.json"
    p.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    (OUT / "manifest.json").write_text(json.dumps(dict(created_unix=int(time.time()), n=len(res),
                                                       sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()}), indent=1), encoding="utf-8")
    print("bodies", len(res), "missing", sum(not r.get("ok", True) for r in res), "with tables", sum(bool(r["tables"]) for r in res))


if __name__ == "__main__":
    main()
