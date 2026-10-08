"""Prepare immutable diagnostic context labels. No trades, search or admission.

Uses existing local hourly snapshots only. Historical nominal availability is
explicitly assumed, never fabricated observed receipt evidence.
"""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import pandas as pd

from research.features.price_regime import FIELDS, HISTORY, LABELS, contract, contract_hash, numeric_regimes, derive
from research.features.market_context import validate_source
from research.execution.context_inputs import complete_observation
from research.validation.regime_reference import reference_regimes


def _json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def prepare(root, destination, *, as_of, days=730):
    root, destination = Path(root).resolve(), Path(destination).resolve()
    when = pd.Timestamp(as_of)
    if when.tzinfo is None or pd.isna(when) or type(days) is not int or days <= 0:
        raise ValueError("aware as-of and positive day window required")
    when = when.tz_convert("UTC")
    if not destination.is_relative_to(root/"work"/"verification"):
        raise ValueError("diagnostic outputs belong under work/verification")
    tables, inputs = {}, []
    for symbol in ("BTC", "ETH", "SOL"):
        path = root/"data"/"historical"/f"{symbol}USDT_1h.parquet"
        raw = path.read_bytes()
        table = pd.read_parquet(BytesIO(raw))
        if not {"timestamp", "open", "high", "low", "close", "volume"} <= set(table):
            raise ValueError("complete OHLCV schema required: " + symbol)
        if pd.api.types.is_numeric_dtype(table.timestamp):
            raise ValueError("numeric timestamps require a separately specified epoch unit")
        # Explicit legacy adapter, not receipt inference.
        dates = pd.DatetimeIndex(pd.to_datetime(table.timestamp, utc=True, errors="raise"))
        if dates.hasnans or not dates.is_monotonic_increasing or not dates.is_unique or (dates.asi8 % (3600*10**9)).any():
            raise ValueError("ordered unique hourly UTC candles required: " + symbol)
        table.index = dates + pd.Timedelta(hours=1)
        table = table.loc[table.index <= when]
        if table.empty:
            raise ValueError("no completed source history: " + symbol)
        tables[symbol] = table
        inputs.append(dict(symbol=symbol, path=path.relative_to(root).as_posix(), sha256=hashlib.sha256(raw).hexdigest(),
                           last_observation=table.index[-1].isoformat(), freshness_lag_hours=(when-table.index[-1]).total_seconds()/3600))
    end = min(t.index[-1] for t in tables.values()) + pd.Timedelta(hours=1)
    start = end - pd.Timedelta(days=days)
    if any(t.index[0] > start-pd.Timedelta(hours=HISTORY-1) for t in tables.values()):
        raise ValueError("insufficient requested scope plus regime warmup; do not silently shrink scope")
    code_paths = ["research/features/price_regime.py", "research/features/market_context.py",
                  "research/execution/context_inputs.py", "research/validation/regime_reference.py",
                  "tools/prepare_regime_labels.py"]
    manifest = dict(schema_version="diagnostic_price_regime_labels_v1", purpose="CONTEXT_ANNOTATION_NOT_ALPHA_EXPERIMENT",
        as_of=when.isoformat(), observation_start=start.isoformat(), observation_end_exclusive=end.isoformat(),
        days=days, symbols=list(tables), specification=contract(), specification_sha256=contract_hash(),
        inputs=inputs, source_hashes={p:hashlib.sha256((root/p).read_bytes()).hexdigest() for p in code_paths},
        availability="nominal_bar_close_assumed", naive_timezone_adapter="explicit_UTC",
        point_in_time_status="NOT_VALIDATED", previously_seen_history=True,
        shadow_allowed=False, live_allowed=False, strategy_search_started=False)
    destination.mkdir(parents=True, exist_ok=False)
    # Save intent before numeric calculation; not a research registration/claim.
    _json(destination/"manifest.json", manifest)
    grid = pd.date_range(start, end, freq="h", inclusive="left")
    outputs, stats = {}, {}
    for symbol, table in tables.items():
        table = table.loc[(table.index >= start-pd.Timedelta(hours=HISTORY-1)) & (table.index < end)]
        records = []
        for observed, row in table.iterrows():
            valid = complete_observation("ohlcv_1h", row)
            raw_values = [float(row[k]) if pd.notna(row[k]) and np.isfinite(row[k]) else None
                          for k in ("open", "high", "low", "close", "volume")]
            digest = hashlib.sha256(json.dumps([symbol, observed.isoformat(), raw_values], separators=(",", ":")).encode()).hexdigest()
            records.append(dict(observed_at=observed, available_at=observed,
                                value=float(row.close) if valid else np.nan, source_hash=digest, proven=False))
        source = validate_source(pd.DataFrame(records))
        values = numeric_regimes(source)
        oracle = reference_regimes(source)
        pd.testing.assert_frame_equal(values[list(FIELDS)], oracle, check_exact=True)
        envelope = derive(source, "regime_code", values=values)
        values.index = pd.DatetimeIndex(source.observed_at)
        values["source_hash"] = envelope.source_hash.to_numpy()
        result = values.reindex(grid)
        result["reason"] = result.reason.fillna("MISSING_SOURCE_BAR")
        result["regime"] = result.regime_code.map(LABELS).fillna("UNKNOWN")
        result["direction"] = result.direction_code.map({-1:"DOWN", 0:"NEUTRAL_TRANSITION", 1:"UP"}).fillna("UNKNOWN")
        result["volatility"] = result.volatility_code.map({0:"NORMAL", 1:"HIGH"}).fillna("UNKNOWN")
        result["symbol"] = symbol
        result["point_in_time_status"] = "NOT_VALIDATED"
        result.index.name = "observed_at"
        outputs[symbol] = result
        counts = result.regime.value_counts().to_dict()
        groups = result.regime.ne(result.regime.shift()).cumsum()
        durations = result.groupby(groups).size()
        stats[symbol] = dict(hours=len(result), counts={str(k):int(v) for k,v in counts.items()},
            unknown_reasons={str(k):int(v) for k,v in result.loc[result.regime.eq("UNKNOWN"), "reason"].value_counts().items()},
            transitions=int(len(durations)-1), median_episode_hours=float(durations.median()),
            independent_mask_mismatches=0)
    for symbol, result in outputs.items():
        result["btc_regime"] = outputs["BTC"].regime
        result["btc_direction"] = outputs["BTC"].direction
        stats[symbol]["btc_local_direction_counts"] = [dict(btc=str(a), local=str(b), hours=int(n))
            for (a,b), n in result.groupby(["btc_direction","direction"]).size().items()]
    data = pd.concat(outputs.values()).reset_index()
    with (destination/"labels.parquet").open("xb") as stream:
        data.to_parquet(stream, index=False)
    report = dict(manifest, statistics=stats,
        labels_sha256=hashlib.sha256((destination/"labels.parquet").read_bytes()).hexdigest(),
        computation_check="PRODUCTION_AND_SEPARATE_REFERENCE_MATCH", scientific_gate_status="NOT_VALIDATED")
    _json(destination/"summary.json", report)
    lines = ["# Rejim başlangıç etiketleri — yalnız bağlam teşhisi", "",
        f"Kapsam (mum kapanışı): {start.isoformat()} → {end.isoformat()} (bitiş hariç).",
        "", "BTC piyasa bağlamı ve her coinin kendi durumu ayrı hesaplandı. Hazır etiketler çalıştırılabilir strateji girdisi değildir; hat ham mumdan yeniden üretir.",
        "", "| Etiket | BTC saat | ETH saat | SOL saat |", "|---|---:|---:|---:|"]
    for label in [*LABELS.values(), "UNKNOWN"]:
        lines.append("| " + label + " | " + " | ".join(str(stats[s]["counts"].get(label, 0)) for s in tables) + " |")
    lines += ["", "Her coinde ayrı hesaplama ile bütün etiket maskeleri aynı: 0 fark.", "",
        "Bu kontrol receipt/PIT veya strateji başarısı değildir. Tarihsel saatler nominal kapanış varsayımıdır; PIT ve bilimsel kapılar NOT_VALIDATED. UNKNOWN giriş izni vermez.",
        "", "Veri indirilmedi, aday taranmadı, risk/stop değiştirilmedi; eski kayıt ve raporlara dokunulmadı.", "",
        "Tanım: docs/REGIME_LABELS_V1.md. Hash ve kapsam: manifest.json; tam sayımlar: summary.json; saatlik etiketler: labels.parquet."]
    with (destination/"summary.md").open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines)+"\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--as-of", required=True)
    parser.add_argument("--days", type=int, default=730)
    args = parser.parse_args()
    report = prepare(args.root, args.output, as_of=args.as_of, days=args.days)
    print(json.dumps(dict(output=str(args.output), statistics=report["statistics"], point_in_time_status="NOT_VALIDATED"), indent=2))


if __name__ == "__main__":
    main()
