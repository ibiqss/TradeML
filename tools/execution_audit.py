"""Live execution & orderbook fill auditor (TradeBOTU Upgrade 1, Python stdlib only).

Audits:
1. CROWD live executor (`tools/crowd_live.py`) vs its dry-fleet mirror (`tools/crowd_dry_fleet.py`).
2. Binance top-20 orderbook VWAP impact (`book_impact_bps`) and resting limit TP depth (`tp_queue_liquidity_usd`).
3. XSM watcher logs (`tools/xsm_paper.py`: `stops.jsonl` and `tp_touches.jsonl`), deduplicated by `(day0, sym)`.

Usage:
  python3 tools/execution_audit.py --live-dir DIR --fleet-dir DIR --xsm-dir DIR [--out-json PATH] [--out-md PATH]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any

DEFAULT_ORDER_USDS = (25.0, 100.0, 500.0)
ORDER_SIDE_ALIASES = {"BUY": "BUY", "B": "BUY", "SELL": "SELL", "S": "SELL"}
POSITION_TO_EXIT_ORDER_SIDE = {"LONG": "SELL", "SHORT": "BUY"}


def _iso_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    try:
        text = path.read_text(encoding="utf-8").strip()
        return json.loads(text) if text else default
    except (OSError, ValueError):
        return default


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except ValueError:
                continue
            if isinstance(obj, dict):
                rows.append(obj)
    except OSError:
        return []
    return rows


def _to_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        x = float(val)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _percentile(sorted_vals: list[float], q: float) -> float | None:
    n = len(sorted_vals)
    if n == 0:
        return None
    if n == 1:
        return sorted_vals[0]
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    return sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])


def _stats(values: list[float]) -> dict[str, Any]:
    clean = sorted(v for v in values if v is not None and math.isfinite(v))
    n = len(clean)
    if n == 0:
        return {"count": 0, "mean": None, "median": None, "p90": None, "min": None, "max": None}
    return {
        "count": n,
        "mean": round(sum(clean) / n, 4),
        "median": round(statistics.median(clean), 4),
        "p90": round(_percentile(clean, 0.90), 4),
        "min": round(clean[0], 4),
        "max": round(clean[-1], 4),
    }


def _parse_levels(levels: Any) -> list[tuple[float, float]]:
    if not isinstance(levels, (list, tuple)):
        return []
    out: list[tuple[float, float]] = []
    for item in levels:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        px = _to_float(item[0])
        qty = _to_float(item[1])
        if px is not None and qty is not None and px > 0.0 and qty > 0.0:
            out.append((px, qty))
    return out


def _norm_order_side(side: Any) -> str:
    """Normalize BUY/SELL order side (accepts BUY/SELL or numeric +1/-1)."""
    if isinstance(side, (int, float)) and not isinstance(side, bool):
        if side > 0:
            return "BUY"
        if side < 0:
            return "SELL"
    key = str(side or "").strip().upper()
    if key in ORDER_SIDE_ALIASES:
        return ORDER_SIDE_ALIASES[key]
    raise ValueError(f"unsupported order side: {side!r}")


def _norm_tp_order_side(side: Any) -> str:
    """Normalize resting limit TP side.

    Accepts explicit order side ('BUY'/'SELL'), position side ('LONG'/'SHORT'),
    or numeric xsm_paper position side (+1.0 for LONG -> SELL TP, -1.0 for SHORT -> BUY TP).
    """
    if isinstance(side, (int, float)) and not isinstance(side, bool):
        if side > 0:
            return "SELL"
        if side < 0:
            return "BUY"
    key = str(side or "").strip().upper()
    if key in ORDER_SIDE_ALIASES:
        return ORDER_SIDE_ALIASES[key]
    if key in POSITION_TO_EXIT_ORDER_SIDE:
        return POSITION_TO_EXIT_ORDER_SIDE[key]
    raise ValueError(f"unsupported TP side: {side!r}")


def book_impact_bps(
    levels: list[list[Any]] | list[tuple[Any, Any]] | None,
    side: str | int | float,
    order_usd: float,
    ref_px: float | None,
) -> dict[str, Any]:
    """Compute exact VWAP execution price and slippage in bps vs ref_px across top-20 levels.

    For BUY orders, levels (asks) are walked ascending and adverse slippage is (vwap - ref_px) / ref_px * 1e4.
    For SELL orders, levels (bids) are walked descending and adverse slippage is (ref_px - vwap) / ref_px * 1e4.
    """
    norm_side = _norm_order_side(side)
    target_usd = _to_float(order_usd)
    if target_usd is None or target_usd < 0.0:
        raise ValueError(f"order_usd must be non-negative, got {order_usd!r}")
    ref = _to_float(ref_px)
    if ref is not None and ref <= 0.0:
        ref = None

    parsed = _parse_levels(levels)
    if not parsed:
        return {
            "order_usd": float(target_usd),
            "ref_px": ref,
            "side": norm_side,
            "vwap": None,
            "slippage_bps": None,
            "fillable_usd": 0.0,
            "filled_usd": 0.0,
            "fits_top20": target_usd == 0.0,
            "levels_used": 0,
        }

    ordered = sorted(parsed, key=lambda x: x[0], reverse=(norm_side == "SELL"))
    fillable_usd = sum(px * qty for px, qty in ordered)

    if target_usd == 0.0:
        return {
            "order_usd": 0.0,
            "ref_px": ref,
            "side": norm_side,
            "vwap": None,
            "slippage_bps": 0.0 if ref is not None else None,
            "fillable_usd": round(fillable_usd, 6),
            "filled_usd": 0.0,
            "fits_top20": True,
            "levels_used": 0,
        }

    remaining = target_usd
    total_usd = 0.0
    total_qty = 0.0
    levels_used = 0
    eps = max(1e-9, target_usd * 1e-12)
    for px, qty in ordered:
        if remaining <= eps:
            break
        lvl_usd = px * qty
        levels_used += 1
        if lvl_usd <= remaining + eps:
            take_usd = min(lvl_usd, remaining) if lvl_usd > remaining else lvl_usd
            take_qty = take_usd / px
            total_usd += take_usd
            total_qty += take_qty
            remaining -= take_usd
        else:
            take_usd = remaining
            take_qty = take_usd / px
            total_usd += take_usd
            total_qty += take_qty
            remaining = 0.0
            break

    fits_top20 = fillable_usd + eps >= target_usd
    filled_usd = target_usd if fits_top20 else total_usd
    vwap = (total_usd / total_qty) if total_qty > 0.0 else None
    slippage_bps: float | None = None
    if vwap is not None and ref is not None:
        sign = 1.0 if norm_side == "BUY" else -1.0
        slippage_bps = sign * (vwap - ref) / ref * 10_000.0

    return {
        "order_usd": float(target_usd),
        "ref_px": ref,
        "side": norm_side,
        "vwap": None if vwap is None else round(vwap, 10),
        "slippage_bps": None if slippage_bps is None else round(slippage_bps, 4),
        "fillable_usd": round(fillable_usd, 6),
        "filled_usd": round(filled_usd, 6),
        "fits_top20": bool(fits_top20),
        "levels_used": levels_used,
    }


def tp_queue_liquidity_usd(
    levels: list[list[Any]] | list[tuple[Any, Any]] | None,
    side: str | int | float,
    tp_px: float,
) -> float:
    """Compute USD liquidity sitting at or better than tp_px for a resting limit TP.

    For a resting SELL limit TP (closing a LONG): sums counterparty bids with price >= tp_px.
    For a resting BUY limit TP (closing a SHORT): sums counterparty asks with price <= tp_px.
    """
    tp_order_side = _norm_tp_order_side(side)
    tp = _to_float(tp_px)
    if tp is None or tp <= 0.0:
        return 0.0
    parsed = _parse_levels(levels)
    if not parsed:
        return 0.0
    if tp_order_side == "SELL":
        total = sum(px * qty for px, qty in parsed if px >= tp)
    else:
        total = sum(px * qty for px, qty in parsed if px <= tp)
    return round(total, 6)


def _resolve_xsm_dir(xsm_dir: str | Path) -> Path:
    root = Path(xsm_dir)
    if (root / "stops.jsonl").exists() or (root / "tp_touches.jsonl").exists():
        return root
    nested = root / "xsm_paper"
    if nested.is_dir():
        return nested
    return root


def _dedup_xsm_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep earliest recorded row per (day0, sym) so 42 sub-books never overcount one coin event."""
    indexed = sorted(enumerate(rows), key=lambda item: (_to_float(item[1].get("at_ms")) or float("inf"), item[0]))
    seen: set[tuple[Any, ...]] = set()
    out: list[dict[str, Any]] = []
    for idx, row in indexed:
        day0 = row.get("day0")
        sym = row.get("sym")
        key = (day0, sym) if (day0 is not None and sym is not None) else ("__row__", idx)
        if key in seen:
            continue
        seen.add(key)
        out.append(row)
    return out


def audit_xsm_watch(
    xsm_dir: str | Path,
    order_usds: tuple[float, ...] = DEFAULT_ORDER_USDS,
) -> dict[str, Any]:
    """Audit XSM watcher logs (`stops.jsonl` and `tp_touches.jsonl`), deduplicated by (day0, sym)."""
    resolved = _resolve_xsm_dir(xsm_dir)
    raw_stops = _read_jsonl(resolved / "stops.jsonl")
    raw_tps = _read_jsonl(resolved / "tp_touches.jsonl")
    stops = _dedup_xsm_rows(raw_stops)
    tps = _dedup_xsm_rows(raw_tps)

    stop_slips: list[float] = []
    fillable_depths: list[float] = []
    impacts_by_size: dict[str, list[dict[str, Any]]] = {f"{amt:g}": [] for amt in order_usds}
    vs_level_by_size: dict[str, list[float]] = {f"{amt:g}": [] for amt in order_usds}

    for row in stops:
        pos_side = _to_float(row.get("side"))
        lvl = _to_float(row.get("level"))
        px = _to_float(row.get("price"))
        slip = _to_float(row.get("slip_bps"))
        if slip is None and pos_side is not None and lvl is not None and px is not None and lvl > 0.0:
            slip = (1.0 if pos_side > 0 else -1.0) * (lvl - px) / lvl * 10_000.0
        if slip is not None:
            stop_slips.append(slip)

        if pos_side is None or pos_side == 0.0:
            continue
        # Stop closes a LONG by selling into bids, or closes a SHORT by buying from asks.
        exit_side = "SELL" if pos_side > 0 else "BUY"
        levels = row.get("bids") if exit_side == "SELL" else row.get("asks")
        if not _parse_levels(levels):
            continue
        ref_snap = px if (px is not None and px > 0.0) else lvl
        depth_added = False
        for amt in order_usds:
            k = f"{amt:g}"
            imp = book_impact_bps(levels, exit_side, amt, ref_snap)
            impacts_by_size[k].append(imp)
            if not depth_added:
                fillable_depths.append(imp["fillable_usd"])
                depth_added = True
            if lvl is not None and lvl > 0.0:
                imp_lvl = book_impact_bps(levels, exit_side, amt, lvl)
                if imp_lvl["slippage_bps"] is not None:
                    vs_level_by_size[k].append(imp_lvl["slippage_bps"])

    book_impact_summary: dict[str, Any] = {}
    for amt in order_usds:
        k = f"{amt:g}"
        rows_k = impacts_by_size[k]
        slips_k = [x["slippage_bps"] for x in rows_k if x["slippage_bps"] is not None]
        st_k = _stats(slips_k)
        lv_slips = vs_level_by_size[k]
        fits_cnt = sum(1 for x in rows_k if x["fits_top20"])
        n_book = len(rows_k)
        book_impact_summary[k] = {
            "order_usd": float(amt),
            "n_with_book": n_book,
            "mean_bps": st_k["mean"],
            "median_bps": st_k["median"],
            "p90_bps": st_k["p90"],
            "max_bps": st_k["max"],
            "mean_vs_level_bps": round(sum(lv_slips) / len(lv_slips), 4) if lv_slips else None,
            "fits_top20_count": fits_cnt,
            "fits_top20_rate": round(fits_cnt / n_book, 4) if n_book > 0 else None,
        }

    throughs: list[float] = []
    tp_liquidities: list[float] = []
    for row in tps:
        pos_side = _to_float(row.get("side"))
        tp_px = _to_float(row.get("tp_px") if row.get("tp_px") is not None else row.get("tp_level"))
        px = _to_float(row.get("price"))
        thr = _to_float(row.get("through_bps"))
        if thr is None and pos_side is not None and tp_px is not None and px is not None and tp_px > 0.0:
            thr = (1.0 if pos_side > 0 else -1.0) * (px - tp_px) / tp_px * 10_000.0
        if thr is not None:
            throughs.append(thr)

        if pos_side is not None and pos_side != 0.0 and tp_px is not None and tp_px > 0.0:
            tp_order_side = "SELL" if pos_side > 0 else "BUY"
            levels = row.get("bids") if tp_order_side == "SELL" else row.get("asks")
            if isinstance(levels, list) and (row.get("bids") is not None or row.get("asks") is not None):
                tp_liquidities.append(tp_queue_liquidity_usd(levels, tp_order_side, tp_px))

    n_thr = len(throughs)
    c0 = sum(1 for v in throughs if v >= 0.0)
    c25 = sum(1 for v in throughs if v >= 25.0)
    c50 = sum(1 for v in throughs if v >= 50.0)
    liq_stats = _stats(tp_liquidities)
    nonzero_liq = sum(1 for v in tp_liquidities if v > 0.0)

    depth_stats = _stats(fillable_depths)
    return {
        "xsm_dir": str(resolved),
        "stops": {
            "count": len(stops),
            "raw_count": len(raw_stops),
            "slip_bps": _stats(stop_slips),
            "fillable_usd": {
                "count": depth_stats["count"],
                "mean": depth_stats["mean"],
                "median": depth_stats["median"],
                "min": depth_stats["min"],
            },
            "book_impact": book_impact_summary,
        },
        "tp_touches": {
            "count": len(tps),
            "raw_count": len(raw_tps),
            "through_bps": _stats(throughs),
            "pass_rates": {
                "gte_0_bps": round(c0 / n_thr, 4) if n_thr > 0 else None,
                "gte_25_bps": round(c25 / n_thr, 4) if n_thr > 0 else None,
                "gte_50_bps": round(c50 / n_thr, 4) if n_thr > 0 else None,
                "counts": {
                    "total": n_thr,
                    "gte_0_bps": c0,
                    "gte_25_bps": c25,
                    "gte_50_bps": c50,
                },
            },
            "queue_liquidity_usd": {
                "n_with_book": liq_stats["count"],
                "nonzero_count": nonzero_liq,
                "nonzero_rate": round(nonzero_liq / liq_stats["count"], 4) if liq_stats["count"] > 0 else None,
                "mean": liq_stats["mean"],
                "median": liq_stats["median"],
                "p90": liq_stats["p90"],
                "min": liq_stats["min"],
                "max": liq_stats["max"],
            },
        },
    }


def _load_exchange_journal(account_dir: Path) -> tuple[dict[str, dict[str, Any]], dict[str, float], dict[str, float], float | None, bool]:
    """Read exchange_journal/YYYY-MM-DD.json if present -> (by_cid, commission_by_asset, funding_by_asset, realized_pnl, has_files)."""
    jdir = account_dir / "exchange_journal"
    if not jdir.is_dir():
        return {}, {}, {}, None, False
    files = sorted(p for p in jdir.glob("????-??-??.json") if p.is_file())
    if not files:
        return {}, {}, {}, None, False

    orders_by_id: dict[tuple[str, str], dict[str, Any]] = {}
    fills_by_order: dict[tuple[str, str], list[dict[str, Any]]] = {}
    seen_fill_ids: set[tuple[str, str]] = set()
    seen_income_ids: set[tuple[str, str]] = set()
    commission_by_asset: dict[str, float] = {}
    funding_by_asset: dict[str, float] = {}
    realized_pnl_total = 0.0
    saw_pnl = False

    for path in files:
        book = _read_json(path, {}) or {}
        sym_hint = str(book.get("symbol") or "")
        for o in book.get("orders") or []:
            sym = str(o.get("symbol") or sym_hint)
            oid = str(o.get("orderId") or "")
            if oid:
                orders_by_id[(sym, oid)] = o
        for f in book.get("fills") or []:
            sym = str(f.get("symbol") or sym_hint)
            fid = f.get("id")
            if fid is not None:
                fkey = (sym, str(fid))
                if fkey in seen_fill_ids:
                    continue
                seen_fill_ids.add(fkey)
            oid = str(f.get("orderId") or "")
            if oid:
                fills_by_order.setdefault((sym, oid), []).append(f)
            asset = str(f.get("commissionAsset") or "USDT")
            comm = _to_float(f.get("commission"))
            if comm is not None:
                commission_by_asset[asset] = commission_by_asset.get(asset, 0.0) + comm
            rpnl = _to_float(f.get("realizedPnl"))
            if rpnl is not None:
                realized_pnl_total += rpnl
                saw_pnl = True
        for inc in book.get("income") or []:
            itype = str(inc.get("incomeType") or "")
            tid = inc.get("tranId")
            if tid is not None:
                ikey = (itype, str(tid))
                if ikey in seen_income_ids:
                    continue
                seen_income_ids.add(ikey)
            if itype == "FUNDING_FEE":
                asset = str(inc.get("asset") or "USDT")
                val = _to_float(inc.get("income"))
                if val is not None:
                    funding_by_asset[asset] = funding_by_asset.get(asset, 0.0) + val

    by_cid: dict[str, dict[str, Any]] = {}
    for key, o in orders_by_id.items():
        cid = str(o.get("clientOrderId") or "")
        if not cid:
            continue
        flist = fills_by_order.get(key, [])
        qty_sum = 0.0
        notional_sum = 0.0
        for f in flist:
            p = _to_float(f.get("price"))
            q = _to_float(f.get("qty"))
            if p is not None and q is not None and q > 0.0:
                notional_sum += p * q
                qty_sum += q
        avg_px = (notional_sum / qty_sum) if qty_sum > 0.0 else _to_float(o.get("avgPrice"))
        if avg_px is not None and avg_px <= 0.0:
            avg_px = None
        by_cid[cid] = {
            "price": avg_px,
            "qty": qty_sum if qty_sum > 0.0 else _to_float(o.get("executedQty")),
            "side": o.get("side"),
            "order_type": str(o.get("type") or "").upper() or None,
            "reduce_only": o.get("reduceOnly"),
        }
    return by_cid, commission_by_asset, funding_by_asset, (realized_pnl_total if saw_pnl else None), True


def _infer_order_type(event: dict[str, Any], order_rec: dict[str, Any] | None, dry_rec: dict[str, Any] | None, j_rec: dict[str, Any] | None, cid: str | None) -> str:
    for src in (event, j_rec, order_rec, dry_rec):
        if not src:
            continue
        for k in ("order_type", "type", "exec_type", "kind_order"):
            v = src.get(k)
            if isinstance(v, str) and v.strip().upper() in ("LIMIT", "MARKET", "STOP", "TP_LIMIT"):
                return v.strip().upper()
    if order_rec and order_rec.get("kind") in ("LIMIT", "MARKET"):
        return str(order_rec["kind"])
    if dry_rec and dry_rec.get("kind") in ("LIMIT", "MARKET", "STOP"):
        return str(dry_rec["kind"])
    if cid:
        low = cid.lower()
        if low.startswith("cl"):
            return "LIMIT"
        if low.startswith(("cm", "cx", "ck")):
            return "MARKET"
        if low.startswith("ct"):
            return "TP_LIMIT"
    return "OTHER"


def _infer_side(event: dict[str, Any], order_rec: dict[str, Any] | None, dry_rec: dict[str, Any] | None, j_rec: dict[str, Any] | None) -> str | None:
    for src in (event, j_rec, dry_rec, order_rec):
        if not src:
            continue
        s = src.get("side")
        if isinstance(s, str) and s.strip().upper() in ("BUY", "SELL"):
            return s.strip().upper()
        q = _to_float(src.get("qty"))
        if q is not None and q != 0.0 and src.get("kind") in ("MARKET", "FLATTEN"):
            return "BUY" if q > 0 else "SELL"
    delta = _to_float(event.get("delta"))
    if delta is not None and delta != 0.0:
        return "BUY" if delta > 0 else "SELL"
    q = _to_float(event.get("qty"))
    if q is not None and q < 0.0 and "side" not in event:
        # Unsigned positive qty cannot determine direction; negative qty implies SELL.
        return "SELL"
    return None


def _iso_day(val: Any) -> str | None:
    if isinstance(val, str) and len(val) >= 10:
        return val[:10]
    if isinstance(val, (int, float)) and not isinstance(val, bool) and val > 0:
        return time.strftime("%Y-%m-%d", time.gmtime(float(val) / 1000.0))
    return None


def _extract_event_day(event: dict[str, Any]) -> str | None:
    for key in ("day", "at"):
        d = _iso_day(event.get(key))
        if d is not None:
            return d
    if event.get("at_ms") is not None:
        return _iso_day(event.get("at_ms"))
    return None


def _audit_crowd_account(account_dir: Path, fleet_entry: dict[str, Any] | None = None) -> dict[str, Any]:
    """Summarize state, equity, fills, TP/stop lifecycle, slippage, and costs for one CROWD account dir."""
    dir_exists = account_dir.is_dir()
    status = _read_json(account_dir / "status.json", {}) or {}
    state = _read_json(account_dir / "state.json", {}) or {}
    dry = _read_json(account_dir / "dry_account.json", {}) or {}
    eq_rows = _read_jsonl(account_dir / "equity.jsonl")
    events = _read_jsonl(account_dir / "events.jsonl")
    j_by_cid, j_comm, j_fund, j_rpnl, has_journal = _load_exchange_journal(account_dir)

    present = bool(dir_exists and (status or state or eq_rows or events or dry or fleet_entry))

    equity = _to_float(status.get("equity"))
    if equity is None and eq_rows:
        equity = _to_float(eq_rows[-1].get("equity"))
    if equity is None and fleet_entry:
        equity = _to_float(fleet_entry.get("equity"))

    start_equity = _to_float(eq_rows[0].get("equity")) if eq_rows else None
    if start_equity is None:
        for e in events:
            if e.get("kind") == "PLAN" and _to_float(e.get("equity")) is not None:
                start_equity = _to_float(e.get("equity"))
                break
    if start_equity is None and equity is not None and fleet_entry and _to_float(fleet_entry.get("total_pct")) is not None:
        denom = 1.0 + float(fleet_entry["total_pct"]) / 100.0
        if denom > 0.0:
            start_equity = equity / denom

    return_pct = ((equity / start_equity - 1.0) * 100.0) if (equity is not None and start_equity and start_equity > 0.0) else None
    if return_pct is None and fleet_entry and _to_float(fleet_entry.get("total_pct")) is not None:
        return_pct = _to_float(fleet_entry.get("total_pct"))

    peak = _to_float(status.get("peak"))
    if peak is None:
        peak = _to_float(state.get("peak"))
    if peak is None and fleet_entry:
        peak = _to_float(fleet_entry.get("peak"))

    killed = status.get("killed")
    if killed is None:
        killed = state.get("killed")
    if killed is None and fleet_entry:
        killed = fleet_entry.get("killed")

    day_str = status.get("day") or _iso_day(state.get("day"))
    if fleet_entry and day_str is None:
        day_str = fleet_entry.get("day")

    # Index decision P prices by (day_iso_date, sym) so fills never compare against another day's P.
    plan_p: dict[tuple[str, str], float] = {}
    orders_by_cid: dict[str, dict[str, Any]] = {}
    for e in events:
        kind = e.get("kind")
        if kind == "PLAN":
            d = _extract_event_day(e)
            for sym, cinfo in (e.get("coins") or {}).items():
                if not isinstance(cinfo, dict):
                    continue
                p_val = _to_float(cinfo.get("P") or cinfo.get("decision_price") or cinfo.get("ref_px") or cinfo.get("close_at_decision_time"))
                if p_val is not None and p_val > 0.0 and d:
                    plan_p[(d, sym)] = p_val
        elif kind in ("LIMIT", "MARKET", "TP_PLACED") and e.get("cid"):
            orders_by_cid[str(e["cid"])] = e

    snapshot_p: dict[str, float] = {}
    snapshot_day: str | None = None
    for src in (status, state):
        src_day = _iso_day(src.get("day"))
        if src_day and snapshot_day is None:
            snapshot_day = src_day
        for sym, cinfo in (src.get("coins") or {}).items():
            if not isinstance(cinfo, dict):
                continue
            p_val = _to_float(cinfo.get("P"))
            if p_val is not None and p_val > 0.0:
                if src_day:
                    plan_p.setdefault((src_day, sym), p_val)
                snapshot_p.setdefault(sym, p_val)

    dry_fills_list = [f for f in (dry.get("fills") or []) if isinstance(f, dict)]
    dry_by_cid = {str(f["cid"]): f for f in dry_fills_list if f.get("cid")}

    # Counters across events.jsonl
    limit_placed = 0
    market_placed = 0
    tp_placed = 0
    tp_filled = 0
    tp_rejected = 0
    tp_cancel_errors = 0
    stop_placed = 0
    stopped = 0
    stop_rejected = 0
    stop_missing = 0
    stop_fallback = 0
    mismatch = 0
    protection_failure = 0
    flatten = 0
    closed_manual = 0
    closed_forced = 0
    closed_unknown = 0
    plan_rejected = 0
    limit_rejected = 0
    market_rejected = 0
    other_errors = 0

    fill_records: dict[tuple[str, Any], dict[str, Any]] = {}
    event_fees_by_cid: dict[str, float] = {}
    event_fees_uncided = 0.0
    event_pnl_total = 0.0
    saw_event_pnl = False
    event_funding_total = 0.0
    saw_event_funding = False

    for idx, e in enumerate(events):
        kind = str(e.get("kind") or "")
        cid = str(e["cid"]) if e.get("cid") else None

        if kind == "LIMIT":
            limit_placed += 1
        elif kind == "MARKET":
            market_placed += 1
        elif kind == "TP_PLACED":
            tp_placed += 1
        elif kind == "TP_FILLED":
            tp_filled += 1
        elif kind == "TP_REJECTED":
            tp_rejected += 1
        elif kind == "TP_CANCEL_ERROR":
            tp_cancel_errors += 1
        elif kind == "STOP":
            stop_placed += 1
        elif kind in ("STOPPED", "STOP_AT_PLACEMENT"):
            stopped += 1
        elif kind in ("STOP_REJECTED", "STOP_CLOSE_REJECTED"):
            stop_rejected += 1
        elif kind == "STOP_MISSING":
            stop_missing += 1
        elif kind == "STOP_FALLBACK":
            stop_fallback += 1
        elif kind == "MISMATCH":
            mismatch += 1
        elif kind == "PROTECTION_FAILURE":
            protection_failure += 1
        elif kind == "FLATTEN":
            flatten += 1
        elif kind == "CLOSED_MANUAL":
            closed_manual += 1
        elif kind == "CLOSED_FORCED":
            closed_forced += 1
        elif kind == "CLOSED_UNKNOWN":
            closed_unknown += 1
        elif kind == "PLAN_REJECTED":
            plan_rejected += 1
        elif kind == "LIMIT_REJECTED":
            limit_rejected += 1
        elif kind == "MARKET_REJECTED":
            market_rejected += 1
        elif kind.endswith("_ERROR"):
            other_errors += 1

        if kind in ("FILL_OBSERVED", "FILL"):
            key = ("cid", cid) if cid else ("idx", idx)
            fill_records[key] = e

        fee_val = _to_float(e.get("fee") if e.get("fee") is not None else e.get("commission"))
        if fee_val is not None:
            ocid = cid or (str(e["order"]) if e.get("order") else None)
            if ocid:
                event_fees_by_cid[ocid] = abs(fee_val)
            else:
                event_fees_uncided += abs(fee_val)

        pnl_val = _to_float(e.get("pnl") if e.get("pnl") is not None else e.get("realizedPnl"))
        if pnl_val is not None:
            event_pnl_total += pnl_val
            saw_event_pnl = True

        fund_val = _to_float(e.get("funding") if e.get("funding") is not None else e.get("funding_fee"))
        if fund_val is not None:
            event_funding_total += fund_val
            saw_event_funding = True

    limit_fills = 0
    market_fills = 0
    other_fills = 0
    slip_all: list[float] = []
    slip_by_type: dict[str, list[float]] = {"LIMIT": [], "MARKET": []}

    # Fallback to dry_account.json fills only if events.jsonl recorded no FILL/FILL_OBSERVED events.
    if fill_records:
        fill_iter = list(fill_records.values())
    else:
        fill_iter = [
            f for f in dry_fills_list
            if str(f.get("kind") or "").upper() in ("LIMIT", "MARKET")
            and not str(f.get("cid") or "").lower().startswith(("ct", "cs"))
        ]

    for f in fill_iter:
        cid = str(f["cid"]) if f.get("cid") else None
        sym = str(f.get("symbol") or "")
        o_rec = orders_by_cid.get(cid) if cid else None
        d_rec = dry_by_cid.get(cid) if cid else None
        j_rec = j_by_cid.get(cid) if cid else None

        otype = _infer_order_type(f, o_rec, d_rec, j_rec, cid)
        if otype == "LIMIT":
            limit_fills += 1
        elif otype == "MARKET":
            market_fills += 1
        else:
            other_fills += 1

        reduce_only = f.get("reduce_only")
        if reduce_only is None and o_rec is not None:
            reduce_only = o_rec.get("reduce_only")
        if reduce_only is None and j_rec is not None:
            reduce_only = j_rec.get("reduce_only")
        if reduce_only is True:
            continue

        fill_px: float | None = None
        for k in ("price", "px", "fill_price", "avg_price", "avgPrice"):
            fill_px = _to_float(f.get(k))
            if fill_px is not None and fill_px > 0.0:
                break
        if fill_px is None and j_rec is not None:
            fill_px = _to_float(j_rec.get("price"))
        if fill_px is None and d_rec is not None:
            fill_px = _to_float(d_rec.get("price"))
        if fill_px is None and otype == "LIMIT" and o_rec is not None:
            fill_px = _to_float(o_rec.get("price"))

        side = _infer_side(f, o_rec, d_rec, j_rec)
        ref_p: float | None = None
        for k in ("P", "decision_price", "ref_px", "close_at_decision_time"):
            ref_p = _to_float(f.get(k))
            if ref_p is not None and ref_p > 0.0:
                break
        if ref_p is None and sym:
            fday = _extract_event_day(f)
            if fday and (fday, sym) in plan_p:
                ref_p = plan_p[(fday, sym)]
            elif snapshot_day is None and sym in snapshot_p:
                ref_p = snapshot_p[sym]

        if fill_px is not None and ref_p is not None and ref_p > 0.0 and side in ("BUY", "SELL"):
            sign = 1.0 if side == "BUY" else -1.0
            sbps = sign * (fill_px - ref_p) / ref_p * 10_000.0
            slip_all.append(sbps)
            if otype in slip_by_type:
                slip_by_type[otype].append(sbps)

    total_fills = limit_fills + market_fills + other_fills
    lm_total = limit_fills + market_fills
    fallback_ratio = round(market_fills / total_fills, 4) if total_fills > 0 else None

    # Costs: prefer authoritative exchange_journal when present to avoid double counting.
    if has_journal:
        cost_source = "exchange_journal"
        comm_by_asset = {k: round(v, 6) for k, v in j_comm.items()}
        comm_paid = round(comm_by_asset.get("USDT", 0.0), 6) if not (set(comm_by_asset) - {"USDT"}) else None
        comm_avail = True
        fund_by_asset = {k: round(v, 6) for k, v in j_fund.items()}
        fund_net = round(fund_by_asset.get("USDT", 0.0), 6) if not (set(fund_by_asset) - {"USDT"}) else None
        fund_avail = True
        realized_pnl = round(j_rpnl, 6) if j_rpnl is not None else None
    elif dry_fills_list or event_fees_by_cid or event_fees_uncided > 0.0:
        cost_source = "dry_account" if dry_fills_list else "events"
        merged_fees = dict(event_fees_by_cid)
        for df in dry_fills_list:
            df_fee = _to_float(df.get("fee"))
            if df_fee is None:
                continue
            df_cid = str(df.get("cid") or "")
            if df_cid:
                merged_fees.setdefault(df_cid, abs(df_fee))
            else:
                event_fees_uncided += abs(df_fee)
        total_comm = sum(merged_fees.values()) + event_fees_uncided
        comm_by_asset = {"USDT": round(total_comm, 6)}
        comm_paid = round(total_comm, 6)
        comm_avail = True
        fund_by_asset = {"USDT": round(event_funding_total, 6)} if saw_event_funding else {}
        fund_net = round(event_funding_total, 6) if saw_event_funding else None
        fund_avail = saw_event_funding
        realized_pnl = round(event_pnl_total, 6) if saw_event_pnl else None
    else:
        cost_source = "events" if events else "none"
        comm_by_asset = {}
        comm_paid = 0.0 if events or status else None
        comm_avail = bool(events or status)
        fund_by_asset = {"USDT": round(event_funding_total, 6)} if saw_event_funding else {}
        fund_net = round(event_funding_total, 6) if saw_event_funding else None
        fund_avail = saw_event_funding
        realized_pnl = round(event_pnl_total, 6) if saw_event_pnl else None

    slip_stats = _stats(slip_all)
    slip_by_type_out = {}
    for k in ("LIMIT", "MARKET"):
        st_k = _stats(slip_by_type[k])
        slip_by_type_out[k] = {"count": st_k["count"], "mean": st_k["mean"], "median": st_k["median"]}

    total_errors = (
        protection_failure + stop_rejected + tp_rejected + tp_cancel_errors
        + limit_rejected + market_rejected + plan_rejected + other_errors
    )

    return {
        "dir": str(account_dir),
        "present": present,
        "mode": status.get("mode"),
        "leg": status.get("leg"),
        "day": day_str,
        "now": status.get("now"),
        "equity": None if equity is None else round(equity, 6),
        "start_equity": None if start_equity is None else round(start_equity, 6),
        "return_pct": None if return_pct is None else round(return_pct, 4),
        "peak": None if peak is None else round(peak, 6),
        "killed": killed,
        "fills": {
            "total": total_fills,
            "limit": limit_fills,
            "market": market_fills,
            "other": other_fills,
            "lm_total": lm_total,
            "market_fallback_ratio": fallback_ratio,
            "limit_placed": limit_placed,
            "market_placed": market_placed,
        },
        "tp": {
            "placed": tp_placed,
            "filled": tp_filled,
            "rejected": tp_rejected,
            "cancel_errors": tp_cancel_errors,
            "fill_rate": round(tp_filled / tp_placed, 4) if tp_placed > 0 else None,
        },
        "stops": {
            "placed": stop_placed,
            "triggered": stopped,
            "rejected": stop_rejected,
            "missing": stop_missing,
            "fallback": stop_fallback,
        },
        "anomalies": {
            "mismatch": mismatch,
            "protection_failure": protection_failure,
            "flatten": flatten,
            "closed_manual": closed_manual,
            "closed_forced": closed_forced,
            "closed_unknown": closed_unknown,
            "plan_rejected": plan_rejected,
            "limit_rejected": limit_rejected,
            "market_rejected": market_rejected,
            "other_errors": other_errors,
            "total_errors": total_errors,
        },
        "entry_slippage_bps": {
            **slip_stats,
            "by_type": slip_by_type_out,
        },
        "costs": {
            "source": cost_source,
            "commission_available": comm_avail,
            "commission_paid_usd": comm_paid,
            "commission_by_asset": comm_by_asset,
            "funding_available": fund_avail,
            "funding_net_usd": fund_net,
            "funding_by_asset": fund_by_asset,
            "realized_pnl_usd": realized_pnl,
        },
        "events_count": len(events),
        "equity_points": len(eq_rows),
    }


def _pair_diff(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    eq_a, eq_b = a.get("equity"), b.get("equity")
    eq_diff_usd = round(eq_a - eq_b, 6) if (eq_a is not None and eq_b is not None) else None
    eq_diff_pct = round((eq_a / eq_b - 1.0) * 100.0, 4) if (eq_a is not None and eq_b is not None and eq_b > 0.0) else None
    ret_a, ret_b = a.get("return_pct"), b.get("return_pct")
    ret_diff_pct = round(ret_a - ret_b, 4) if (ret_a is not None and ret_b is not None) else None
    return {
        "equity_diff_usd": eq_diff_usd,
        "equity_diff_pct": eq_diff_pct,
        "return_diff_pct": ret_diff_pct,
    }


def audit_live_vs_mirror(
    live_dir: str | Path,
    fleet_dir: str | Path,
    mirror_key: str = "H_SOL_SPK_25",
    raw_mirror_key: str = "H_SOL_25",
) -> dict[str, Any]:
    """Compare live CROWD executor logs against its dry-fleet mirror (and raw non-SPK baseline)."""
    live_path = Path(live_dir) if live_dir else Path()
    fleet_path = Path(fleet_dir) if fleet_dir else Path()
    fleet_meta = (_read_json(fleet_path / "fleet.json", {}) or {}) if fleet_dir else {}
    fleet_accts = fleet_meta.get("accounts") or {}

    live = _audit_crowd_account(live_path) if live_dir else _audit_crowd_account(Path("__missing__"))
    mirror = _audit_crowd_account(fleet_path / mirror_key, fleet_accts.get(mirror_key)) if fleet_dir else _audit_crowd_account(Path("__missing__"))
    raw_mirror = _audit_crowd_account(fleet_path / raw_mirror_key, fleet_accts.get(raw_mirror_key)) if fleet_dir else _audit_crowd_account(Path("__missing__"))

    lvm = _pair_diff(live, mirror)
    fb_live = live["fills"]["market_fallback_ratio"]
    fb_mir = mirror["fills"]["market_fallback_ratio"]
    slip_live = live["entry_slippage_bps"]["mean"]
    slip_mir = mirror["entry_slippage_bps"]["mean"]
    lvm.update({
        "fill_count_diff": live["fills"]["total"] - mirror["fills"]["total"],
        "market_fallback_ratio_diff": round(fb_live - fb_mir, 4) if (fb_live is not None and fb_mir is not None) else None,
        "tp_filled_diff": live["tp"]["filled"] - mirror["tp"]["filled"],
        "entry_slippage_diff_bps": round(slip_live - slip_mir, 4) if (slip_live is not None and slip_mir is not None) else None,
    })

    return {
        "mirror_key": mirror_key,
        "raw_mirror_key": raw_mirror_key,
        "live": live,
        "mirror": mirror,
        "raw_mirror": raw_mirror,
        "comparison": {
            "live_vs_mirror": lvm,
            "live_vs_raw_mirror": _pair_diff(live, raw_mirror),
            "mirror_vs_raw_mirror": _pair_diff(mirror, raw_mirror),
        },
    }


def _fmt_num(val: float | None, nd: int = 2, suffix: str = "") -> str:
    if val is None:
        return "-"
    return f"{val:.{nd}f}{suffix}"


def _fmt_pct_ratio(val: float | None) -> str:
    if val is None:
        return "-"
    return f"{val * 100.0:.1f}%"


def render_markdown(report: dict[str, Any]) -> str:
    """Render a concise bilingual (TR/EN) Markdown execution & orderbook audit report."""
    lines = [
        "# TradeBOTU Execution & Orderbook Audit / Emir Iletim ve Emir Defteri Denetimi",
        "",
        f"- Generated (UTC): `{report.get('generated_at', '-')}`",
    ]

    lvm = report.get("live_vs_mirror")
    if lvm:
        lines += [
            "",
            f"## 1. Live vs Dry Mirror (`{lvm['mirror_key']}` & `{lvm['raw_mirror_key']}`)",
            "",
            "| Track | Present | Equity ($) | Return (%) | Fills (L/M) | Mkt Fallback | TP (P/F/R) | Stops (P/T) | Mismatch/Err | Entry Slip (bps) | Comm ($) | Funding ($) |",
            "|---|---|---:|---:|---|---:|---|---|---|---:|---:|---:|",
        ]
        for label, key in (("Live", "live"), (lvm["mirror_key"], "mirror"), (lvm["raw_mirror_key"], "raw_mirror")):
            a = lvm[key]
            fills_str = f"{a['fills']['total']} ({a['fills']['limit']}/{a['fills']['market']})"
            tp_str = f"{a['tp']['placed']}/{a['tp']['filled']}/{a['tp']['rejected']}"
            st_str = f"{a['stops']['placed']}/{a['stops']['triggered']}"
            anom_str = f"{a['anomalies']['mismatch']}/{a['anomalies']['total_errors']}"
            slip_mean = a["entry_slippage_bps"]["mean"]
            slip_str = _fmt_num(slip_mean, 1) if a["entry_slippage_bps"]["count"] else "-"
            lines.append(
                f"| {label} | {a['present']} | {_fmt_num(a['equity'], 2)} | {_fmt_num(a['return_pct'], 2, '%')} | "
                f"{fills_str} | {_fmt_pct_ratio(a['fills']['market_fallback_ratio'])} | {tp_str} | {st_str} | "
                f"{anom_str} | {slip_str} | {_fmt_num(a['costs']['commission_paid_usd'], 4)} | {_fmt_num(a['costs']['funding_net_usd'], 4)} |"
            )
        cmp_lm = lvm["comparison"]["live_vs_mirror"]
        cmp_lr = lvm["comparison"]["live_vs_raw_mirror"]
        lines += [
            "",
            f"- **Live vs {lvm['mirror_key']}**: diff `${_fmt_num(cmp_lm['equity_diff_usd'], 2)}` (`{_fmt_num(cmp_lm['equity_diff_pct'], 2, '%')}`), "
            f"return diff `{_fmt_num(cmp_lm['return_diff_pct'], 2, '%')}`, fill diff `{cmp_lm['fill_count_diff']}`, "
            f"slippage diff `{_fmt_num(cmp_lm['entry_slippage_diff_bps'], 1, ' bps')}`",
            f"- **Live vs {lvm['raw_mirror_key']}**: diff `${_fmt_num(cmp_lr['equity_diff_usd'], 2)}` (`{_fmt_num(cmp_lr['equity_diff_pct'], 2, '%')}`)",
        ]
        if lvm["live"]["fills"]["total"] == 0:
            lines.append("- Note: Live account has `0` executed fills so far (clean zero-state).")

    xw = report.get("xsm_watch")
    if xw:
        st = xw["stops"]
        tp = xw["tp_touches"]
        lines += [
            "",
            "## 2. XSM Watch Microstructure (`stops.jsonl` & `tp_touches.jsonl`, deduplicated by `(day0, sym)`)",
            "",
            f"### Stops: `{st['count']}` unique (`{st['raw_count']}` raw)",
            "",
            f"- `slip_bps`: mean `{_fmt_num(st['slip_bps']['mean'], 1)}`, median `{_fmt_num(st['slip_bps']['median'], 1)}`, "
            f"p90 `{_fmt_num(st['slip_bps']['p90'], 1)}`, max `{_fmt_num(st['slip_bps']['max'], 1)}`",
            f"- Top-20 side depth ($): mean `{_fmt_num(st['fillable_usd']['mean'], 0)}`, median `{_fmt_num(st['fillable_usd']['median'], 0)}`, "
            f"min `{_fmt_num(st['fillable_usd']['min'], 0)}`",
            "",
            "| Order Size ($) | Snapshots | Impact Mean (bps) | Median (bps) | P90 (bps) | Max (bps) | Vs Level Mean (bps) | Fits Top-20 |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for size_key, row in st["book_impact"].items():
            lines.append(
                f"| ${size_key} | {row['n_with_book']} | {_fmt_num(row['mean_bps'], 1)} | {_fmt_num(row['median_bps'], 1)} | "
                f"{_fmt_num(row['p90_bps'], 1)} | {_fmt_num(row['max_bps'], 1)} | {_fmt_num(row['mean_vs_level_bps'], 1)} | "
                f"{_fmt_pct_ratio(row['fits_top20_rate'])} ({row['fits_top20_count']}/{row['n_with_book']}) |"
            )

        pr = tp["pass_rates"]
        ql = tp["queue_liquidity_usd"]
        lines += [
            "",
            f"### TP Touches: `{tp['count']}` unique (`{tp['raw_count']}` raw)",
            "",
            f"- `through_bps`: mean `{_fmt_num(tp['through_bps']['mean'], 1)}`, median `{_fmt_num(tp['through_bps']['median'], 1)}`, "
            f"p90 `{_fmt_num(tp['through_bps']['p90'], 1)}`, max `{_fmt_num(tp['through_bps']['max'], 1)}`",
            f"- Pass rates: `>= 0 bps` `{_fmt_pct_ratio(pr['gte_0_bps'])}` | `>= 25 bps` `{_fmt_pct_ratio(pr['gte_25_bps'])}` | "
            f"`>= 50 bps` `{_fmt_pct_ratio(pr['gte_50_bps'])}` (n={pr['counts']['total']})",
            f"- Top-20 liquidity at/better than `tp_px`: n=`{ql['n_with_book']}`, nonzero `{_fmt_pct_ratio(ql['nonzero_rate'])}`, "
            f"mean `${_fmt_num(ql['mean'], 0)}`, median `${_fmt_num(ql['median'], 0)}`, p90 `${_fmt_num(ql['p90'], 0)}`",
        ]

    lines.append("")
    return "\n".join(lines)


def run_audit(
    live_dir: str | Path | None = None,
    fleet_dir: str | Path | None = None,
    xsm_dir: str | Path | None = None,
    mirror_key: str = "H_SOL_SPK_25",
    raw_mirror_key: str = "H_SOL_25",
) -> dict[str, Any]:
    """Run all requested audit modules and assemble a single JSON-serializable report."""
    report: dict[str, Any] = {
        "schema_version": "execution_audit_v1",
        "generated_at": _iso_now(),
    }
    if live_dir is not None or fleet_dir is not None:
        report["live_vs_mirror"] = audit_live_vs_mirror(
            live_dir or "",
            fleet_dir or "",
            mirror_key=mirror_key,
            raw_mirror_key=raw_mirror_key,
        )
    if xsm_dir is not None:
        report["xsm_watch"] = audit_xsm_watch(xsm_dir)
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--live-dir", default=None, help="CROWD live state directory")
    ap.add_argument("--fleet-dir", default=None, help="CROWD dry-fleet root directory")
    ap.add_argument("--xsm-dir", default=None, help="XSM paper state directory (containing stops.jsonl / tp_touches.jsonl)")
    ap.add_argument("--mirror-key", default="H_SOL_SPK_25")
    ap.add_argument("--raw-mirror-key", default="H_SOL_25")
    ap.add_argument("--out-json", default=None, help="Optional output path for full JSON report")
    ap.add_argument("--out-md", default=None, help="Optional output path for Markdown report")
    args = ap.parse_args(argv)

    if args.live_dir is None and args.fleet_dir is None and args.xsm_dir is None:
        ap.error("at least one of --live-dir, --fleet-dir, or --xsm-dir is required")

    report = run_audit(
        live_dir=args.live_dir,
        fleet_dir=args.fleet_dir,
        xsm_dir=args.xsm_dir,
        mirror_key=args.mirror_key,
        raw_mirror_key=args.raw_mirror_key,
    )
    if args.out_json:
        _atomic_write(Path(args.out_json), json.dumps(report, indent=2) + "\n")
    if args.out_md:
        _atomic_write(Path(args.out_md), render_markdown(report))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
