"""Resolve and attest the frozen 69k LONG *raw* strategy lineage.

The 69k parent is easy to confuse with the later pyramid, wallet, stop and
context experiments.  This module makes the executable source explicit:

``per-symbol feature separator -> causal loss-gate combo -> H48/H96 extension
policy -> chronological loss pause -> closed 1h signal / N+5 open``.

The reference parent ledger is used only for parity comparison.  It is never
read to generate signals.  The manifest is research metadata only; it cannot
create a candidate, shadow bundle, live config or order.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
BLUEPRINT = ROOT / "analysis/strategy_factory/blueprints/long_69k_parent_core_v1.json"
RAW_SIGNAL_MODULE = ROOT / "analysis/strategy_factory/long_per_symbol_feature_separator_search.py"
RAW_SIGNAL_REPORT = ROOT / "analysis/reports/long_per_symbol_feature_separator_search_730d_20260828_mc100_top5.json"
LOSS_GATE_MODULE = ROOT / "analysis/strategy_factory/long_50k_combo_circuit_breaker_search.py"
LOSS_GATE_REPORT = ROOT / "analysis/reports/long_50k_loss_gate_combo_search_730d_20260828.json"
SCHEDULER_MODULE = ROOT / "analysis/strategy_factory/long_50k_rolling_loss_window_search.py"
CANONICAL_ADAPTER = ROOT / "analysis/strategy_factory/long_69k_parent_reconstruction.py"
RECONSTRUCTION_REPORT = ROOT / "analysis/reports/long_69k_parent_reconstruction_20260904.json"
RECONSTRUCTED_LEDGER = ROOT / "analysis/reports/long_69k_parent_reconstruction_ledger_20260904.csv"
RAW_REFERENCE_REPORT = ROOT / "analysis/reports/long_69k_raw_parent_reference_20260904.json"
REGIME_MIX_REPORT = ROOT / "analysis/reports/long_69k_parent_regime_mix_20260904.json"
REFERENCE_LEDGER = ROOT / "analysis/reports/long_69k_parent_reconstruction_ledger_20260831.csv"

EXPECTED_TRADES = 250
EXPECTED_NET_BPS = 69255.74988684748


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _resolve(path: Path) -> Path:
    """Resolve only the explicitly managed strategy-surface relocation."""

    if path.exists():
        return path
    archived = ROOT / "archive" / "strategy_surface_overflow_20260903" / path.name
    return archived if archived.exists() else path


def _relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path.resolve())


def _sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _signature(path: Path) -> dict[str, Any]:
    resolved = _resolve(path)
    exists = resolved.is_file()
    return {
        "declared_path": _relative(path),
        "resolved_path": _relative(resolved),
        "exists": exists,
        "sha256": _sha256(resolved),
        "size_bytes": resolved.stat().st_size if exists else None,
        "mtime": resolved.stat().st_mtime if exists else None,
    }


def _load(path: Path) -> dict[str, Any]:
    resolved = _resolve(path)
    if not resolved.is_file():
        return {}
    try:
        value = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def _blueprint_identity(blueprint: dict[str, Any]) -> dict[str, Any]:
    setup = blueprint.get("setup") if isinstance(blueprint.get("setup"), dict) else {}
    trigger = blueprint.get("trigger") if isinstance(blueprint.get("trigger"), dict) else {}
    exit_model = blueprint.get("exit_model") if isinstance(blueprint.get("exit_model"), dict) else {}
    return {
        "strategy_id": blueprint.get("id"),
        "name": blueprint.get("name"),
        "side": blueprint.get("side"),
        "timeframe": blueprint.get("timeframe"),
        "symbols": blueprint.get("symbols", []),
        "regime": ["SIDEWAYS_LOWVOL", "TRANSITION"],
        "mechanism_id": blueprint.get("mechanism_id"),
        "market_mechanism": blueprint.get("market_mechanism"),
        "raw_signal_setup": setup.get("per_symbol_structure"),
        "trigger": trigger.get("signal"),
        "entry": trigger.get("fill"),
        "exit": exit_model.get("base"),
        "extension": exit_model.get("extension"),
    }


def build_manifest() -> dict[str, Any]:
    blueprint = _load(BLUEPRINT)
    reconstruction = _load(RECONSTRUCTION_REPORT)
    raw_report = _load(RAW_SIGNAL_REPORT)
    combo_report = _load(LOSS_GATE_REPORT)
    raw_reference = _load(RAW_REFERENCE_REPORT)
    regime_mix = _load(REGIME_MIX_REPORT)

    artifacts = [
        ("blueprint", BLUEPRINT),
        ("raw_signal_module", RAW_SIGNAL_MODULE),
        ("raw_signal_report", RAW_SIGNAL_REPORT),
        ("loss_gate_module", LOSS_GATE_MODULE),
        ("loss_gate_report", LOSS_GATE_REPORT),
        ("scheduler_module", SCHEDULER_MODULE),
        ("canonical_adapter", CANONICAL_ADAPTER),
        ("reconstruction_report", RECONSTRUCTION_REPORT),
        ("reconstructed_ledger", RECONSTRUCTED_LEDGER),
        ("raw_reference_report", RAW_REFERENCE_REPORT),
        ("regime_attribution_report", REGIME_MIX_REPORT),
        ("raw_parent_reference_ledger", REFERENCE_LEDGER),
    ]
    signatures = {name: _signature(path) for name, path in artifacts}
    all_artifacts_present = all(item["exists"] for item in signatures.values())

    actual = reconstruction.get("actual") if isinstance(reconstruction.get("actual"), dict) else {}
    parity = reconstruction.get("parity") if isinstance(reconstruction.get("parity"), dict) else {}
    signal_pass = (
        reconstruction.get("status") == "PARENT_PARITY_PASS"
        and parity.get("pass") is True
        and int(actual.get("generated_trades", -1)) == EXPECTED_TRADES
        and abs(float(actual.get("generated_net_return_bps", float("nan"))) - EXPECTED_NET_BPS) <= 1e-5
    )

    raw_result = raw_report.get("results", [{}])[0] if raw_report.get("results") else {}
    combo_result = combo_report.get("results", [{}])[0] if combo_report.get("results") else {}
    combo_gates = combo_result.get("gates", []) if isinstance(combo_result, dict) else []
    scheduler = reconstruction.get("source", {}).get("scheduler", {})
    raw_source_report = _resolve(RAW_SIGNAL_REPORT)
    combo_source_report = _resolve(LOSS_GATE_REPORT)

    return {
        "schema_version": "long_69k_raw_strategy_manifest_v1",
        "manifest": "LONG_69K_RAW_STRATEGY",
        "generated_at": _now(),
        "research_only": True,
        "strategy_candidate_generation": False,
        "shadow_bundle_generation": False,
        "live_promotion": False,
        "status": "RAW_STRATEGY_LOCATED_AND_RECONSTRUCTED" if signal_pass and all_artifacts_present else "RAW_STRATEGY_NON_COMPARABLE",
        "identity": _blueprint_identity(blueprint),
        "raw_pipeline": {
            "source_of_signals": {
                "module": _relative(RAW_SIGNAL_MODULE),
                "report": _relative(raw_source_report),
                "report_sha256": _sha256(raw_source_report),
                "selected_result_rank": 1,
                "family": raw_result.get("mechanism_research", {}).get("family"),
                "selection": raw_result.get("mechanism_research", {}).get("selection"),
                "pooled_full": raw_result.get("pooled", {}).get("full"),
                "signals_are_generated_from_raw_bars": True,
            },
            "causal_loss_gate": {
                "module": _relative(LOSS_GATE_MODULE),
                "report": _relative(combo_source_report),
                "report_sha256": _sha256(combo_source_report),
                "selected_result_rank": 1,
                "gate_count": len(combo_gates),
                "gates": combo_gates,
                "outcomes_used_only_after_exit": True,
            },
            "extension_policy": {
                "policy_id": reconstruction.get("source", {}).get("extension_mix"),
                "base_horizon_bars": 48,
                "extension_horizon_bars": 96,
                "module": _relative(SCHEDULER_MODULE),
            },
            "chronological_scheduler": scheduler,
            "execution_contract": {
                "signal": "closed 1h candle N",
                "entry": "open of N+5 (N+1 executable open plus four-bar latency)",
                "exit": "H48 vertical barrier, with explicitly declared symbol-specific H96 extension",
                "fees_and_slippage": "frozen base costs from the canonical contract",
            },
        },
        "reference_comparison": {
            "source_kind": "canonical_raw_parent_ledger",
            "reconstruction_report": _relative(_resolve(RECONSTRUCTION_REPORT)),
            "reconstruction_report_sha256": _sha256(_resolve(RECONSTRUCTION_REPORT)),
            "reference_ledger": _relative(_resolve(REFERENCE_LEDGER)),
            "reference_ledger_sha256": _sha256(_resolve(REFERENCE_LEDGER)),
            "used_reference_ledger_to_generate_signals": False,
            "used_reference_ledger_for_parity_comparison": True,
            "expected_trades": EXPECTED_TRADES,
            "expected_net_return_bps": EXPECTED_NET_BPS,
            "actual": actual,
            "parity": parity,
        },
        "raw_reference": {
            "report": _relative(_resolve(RAW_REFERENCE_REPORT)),
            "report_sha256": _sha256(_resolve(RAW_REFERENCE_REPORT)),
            "overall": raw_reference.get("overall", {}),
            "stress": raw_reference.get("stress", {}),
            "source": raw_reference.get("source", {}),
        },
        "regime_attribution": {
            "report": _relative(_resolve(REGIME_MIX_REPORT)),
            "report_sha256": _sha256(_resolve(REGIME_MIX_REPORT)),
            "trade_count": regime_mix.get("trade_count"),
            "summary": regime_mix.get("regime_summary", []),
            "unmatched": regime_mix.get("unmatched"),
            "interpretation": regime_mix.get("interpretation"),
        },
        "artifact_signatures": signatures,
        "independent_source_validation": {
            "signal_replay": {
                "status": "PASS" if signal_pass else "BLOCKED",
                "mode": "standalone_raw_reconstruction",
                "used_trade_ledger": False,
            "comparison_ledger_used": True,
            "comparison_ledger_kind": "canonical_raw_parent_ledger",
                "signal_source": _relative(CANONICAL_ADAPTER),
                "artifact_path": _relative(_resolve(RECONSTRUCTION_REPORT)),
                "artifact_sha256": _sha256(_resolve(RECONSTRUCTION_REPORT)),
                "trade_count": actual.get("generated_trades"),
                "net_return_bps": actual.get("generated_net_return_bps"),
            },
            "data_lineage": {
                "status": "NOT_ASSERTED",
                "reason": "Raw strategy is located and replayed, but independent immutable input/feature snapshots are a separate gate.",
            },
            "execution_replay": {
                "status": "NOT_ASSERTED",
                "reason": "Canonical raw reconstruction is not a second independent execution engine.",
            },
        },
        "notes": [
            "This is the ham 69k parent, not the 50k/57k context screen, a pyramid, a wallet replay, or an exit overlay.",
            "The canonical raw parent ledger is comparison-only; signals are generated by the raw pipeline and current data loaders.",
            "The original long_50k_overfit_audit filename is retained only as historical lineage behind the explicit long_69k_raw_parent_reference pointer.",
            "The frozen 69k is composed of approximately 57,046.65 bps from SIDEWAYS_LOWVOL, 12,274.28 bps from TRANSITION, and -65.18 bps from SIDEWAYS_SHOCK.",
            "A located raw strategy is not automatically quality-validated or live-eligible.",
        ],
    }


def write_markdown(manifest: dict[str, Any], path: Path) -> None:
    identity = manifest.get("identity", {})
    pipeline = manifest.get("raw_pipeline", {})
    comparison = manifest.get("reference_comparison", {})
    regime = manifest.get("regime_attribution", {})
    lines = [
        "# LONG 69K Raw Strategy Manifest",
        "",
        f"Durum: **{manifest.get('status')}**",
        "",
        "Bu belge 69K ham parent stratejinin hangi kod ve rapor zincirinden üretildiğini sabitler. Pyramid, risk-sized wallet, stop/exit overlay ve context screen bu zincirin parçası değildir.",
        "",
        f"- Strategy: `{identity.get('strategy_id')}` / `{identity.get('mechanism_id')}`",
        f"- Side/timeframe: `{identity.get('side')}` / `{identity.get('timeframe')}`",
        f"- Entry: `{pipeline.get('execution_contract', {}).get('entry')}`",
        f"- Exit: `{pipeline.get('execution_contract', {}).get('exit')}`",
        f"- Expected parent: `{comparison.get('expected_trades')}` trades / `{comparison.get('expected_net_return_bps')}` bps",
        "- Regime attribution: `SIDEWAYS_LOWVOL 57,046.65 bps` + `TRANSITION 12,274.28 bps` + `SIDEWAYS_SHOCK -65.18 bps`",
        "",
        "## Ham zincir",
        "",
        "1. Per-symbol feature separator ham sinyal maskesi.",
        "2. Causal loss-gate combo ile sinyal koşulları.",
        "3. Kayıtlı H48/H96 extension policy.",
        "4. Global 2 kayıp / 48 saat pencere / 48 saat pause scheduler.",
        "5. Kapalı 1H N sinyali, N+5 açık giriş ve dikey horizon çıkışı.",
        "",
        "## Parity",
        "",
        f"Raw reconstruction: `{comparison.get('parity', {}).get('pass')}`; generated trades: `{comparison.get('actual', {}).get('generated_trades')}`; generated net: `{comparison.get('actual', {}).get('generated_net_return_bps')}` bps.",
        "Canonical raw parent ledger yalnızca karşılaştırma için kullanıldı; sinyal üretiminde kullanılmadı.",
        "",
        "## Gate sınırı",
        "",
        "Manifestin LOCATED_AND_RECONSTRUCTED olması independent data lineage, ikinci execution engine, risk-sized replay, stress veya lockbox kapılarının geçtiği anlamına gelmez.",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", default=str(ROOT / "analysis/reports/long_69k_raw_strategy_manifest_20260904.json"))
    parser.add_argument("--markdown", default=str(ROOT / "analysis/reports/long_69k_raw_strategy_manifest_20260904.md"))
    args = parser.parse_args()
    manifest = build_manifest()
    manifest["manifest_hash"] = hashlib.sha256(
        json.dumps(manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    output = Path(args.save).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    write_markdown(manifest, Path(args.markdown).resolve())
    print(json.dumps({"status": manifest["status"], "manifest": str(output), "markdown": str(Path(args.markdown).resolve())}, ensure_ascii=False))
    return 0 if manifest["status"] == "RAW_STRATEGY_LOCATED_AND_RECONSTRUCTED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
