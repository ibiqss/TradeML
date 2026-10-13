"""Build the US macro event calendar (FOMC statements, CPI releases) 2022-01 -> 2026-10 from saved public pages.

Sources (fetched 2026-10-13, saved under data/snapshots/macro_events_20261013/raw/):
  - federalreserve.gov/monetarypolicy/fomccalendars.htm (direct fetch): meeting date ranges 2021-2027.
  - bls.gov/bls/news-release/cpi.htm (BLS archived CPI releases; bls.gov returns 403 to scripts, so fetched via
    web.archive.org 'id_' snapshot): archive file names carry the release date (cpi_MMDDYYYY.htm).
  - bls.gov/schedule/news_release/cpi.htm (via web.archive.org): confirms the 08:30 AM ET release time.
Release times: FOMC statement 14:00 America/New_York on the last day of the meeting; CPI 08:30 America/New_York.
Notation votes (e.g. 2025-08-22) are not policy-rate decisions and are excluded.

Usage: python tools/agent_macro_calendar.py
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/snapshots/macro_events_20261013"
RAW = OUT / "raw"
START, END = pd.Timestamp("2022-01-01", tz="UTC"), pd.Timestamp("2026-10-11", tz="UTC")
MONTHS = {m: i for i, m in enumerate(["January", "February", "March", "April", "May", "June", "July", "August", "September",
                                      "October", "November", "December"], 1)}
MON3 = {k[:3]: v for k, v in MONTHS.items()}


def fomc_rows():
    h = (RAW / "federalreserve_fomccalendars.html").read_text(encoding="utf-8", errors="replace")
    years = [(m.start(), int(m.group(1))) for m in re.finditer(r"(\d{4}) FOMC Meetings", h)]
    rows = []
    for m in re.finditer(r'fomc-meeting__month[^>]*>\s*<strong>([^<]+)</strong>.*?fomc-meeting__date[^>]*>([^<]+)<', h, re.S):
        year = [y for pos, y in years if pos < m.start()][-1]  # nearest year heading before this meeting
        month_txt, date_txt = m.group(1).strip(), m.group(2).strip()
        if "notation" in date_txt.lower() or "unscheduled" in date_txt.lower() and "-" not in date_txt:
            rows.append(dict(kind="FOMC_EXCLUDED", note=f"{year} {month_txt} {date_txt}"))
            continue
        last_month = month_txt.split("/")[-1]
        day = int(re.findall(r"\d+", date_txt)[-1])
        mon = MON3[last_month[:3]]
        local = pd.Timestamp(year=year, month=mon, day=day, hour=14).tz_localize("America/New_York")
        rows.append(dict(kind="FOMC", local=local, note=f"meeting {month_txt} {date_txt} {year}" + (" (SEP)" if "*" in date_txt else "")))
    return rows


def cpi_rows():
    h = (RAW / "bls_cpi_archive_via_wayback.html").read_text(encoding="utf-8", errors="replace")
    rows = []
    for href, mmddyyyy, label in re.findall(r'<li>\s*<a[^>]*href="([^"]*cpi_(\d{8})\.htm)"[^>]*>([^<]*)</a>', h):
        d = pd.Timestamp(year=int(mmddyyyy[4:]), month=int(mmddyyyy[:2]), day=int(mmddyyyy[2:4]), hour=8, minute=30)
        rows.append(dict(kind="CPI", local=d.tz_localize("America/New_York"), note=label.strip()))
    sched = (RAW / "bls_cpi_schedule_via_wayback.html").read_text(encoding="utf-8", errors="replace")
    assert "08:30 AM" in sched, "schedule page does not confirm 08:30 release time"
    return rows


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    rows = fomc_rows() + cpi_rows()
    excluded = [r["note"] for r in rows if r["kind"] == "FOMC_EXCLUDED"]
    ev = pd.DataFrame([r for r in rows if r["kind"] != "FOMC_EXCLUDED"])
    ev["release_utc"] = ev["local"].map(lambda t: t.tz_convert("UTC"))
    ev["release_local"] = ev["local"].map(lambda t: t.isoformat())
    ev = ev[(ev["release_utc"] >= START) & (ev["release_utc"] < END)].sort_values("release_utc").drop(columns="local")
    ev["event_date"] = ev["release_utc"].dt.strftime("%Y-%m-%d")
    ev["source"] = ev["kind"].map({"FOMC": "federalreserve.gov fomccalendars.htm (direct fetch)",
                                   "CPI": "bls.gov archived CPI news releases (via web.archive.org)"})
    ev["verified"] = True
    ev = ev[["event_date", "kind", "release_utc", "release_local", "note", "source", "verified"]].reset_index(drop=True)
    ev["release_utc"] = ev["release_utc"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    OUT.mkdir(parents=True, exist_ok=True)
    ev.to_csv(OUT / "events.csv", index=False)
    counts = ev.groupby([ev["event_date"].str[:4], "kind"]).size().unstack(fill_value=0).to_dict(orient="index")
    manifest = dict(schema_version="macro_events_v1", created="2026-10-13", window=[str(START.date()), str(END.date())],
                    builder="tools/agent_macro_calendar.py",
                    sources={p.name: dict(sha256=hashlib.sha256(p.read_bytes()).hexdigest(), bytes=p.stat().st_size) for p in sorted(RAW.iterdir())},
                    urls=dict(fomc="https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm",
                              cpi_archive="https://web.archive.org/web/2026id_/https://www.bls.gov/bls/news-release/cpi.htm",
                              cpi_schedule="https://web.archive.org/web/2026id_/https://www.bls.gov/schedule/news_release/cpi.htm"),
                    release_time_rule=dict(FOMC="14:00 America/New_York, last meeting day", CPI="08:30 America/New_York"),
                    excluded=excluded, counts_by_year=counts, n_events=int(len(ev)),
                    notes=["All dates parsed from fetched pages; none from memory.",
                           "October 2025 CPI was not published (2025 appropriations lapse); September 2025 CPI released 2025-10-24.",
                           "events.csv sha256 below."])
    manifest["events_csv_sha256"] = hashlib.sha256((OUT / "events.csv").read_bytes()).hexdigest()
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(ev.to_string())
    print(counts, "excluded:", excluded)


if __name__ == "__main__":
    main()
