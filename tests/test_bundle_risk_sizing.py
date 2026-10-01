import pandas as pd

from live_trading.core.config import BotConfig
from live_trading.core.research_paper import ResearchPaperBroker
from tests.shadow_bundle_fixture import make_bundle
from live_trading.core.risk_engine import RiskEngine


def test_versioned_bundle_enables_risk_sizing_without_global_flag(tmp_path):
    bundle_path, payload = make_bundle(tmp_path / "bundle", "SYNTHETIC_RISK", leverage=10, risk_sizing=True)
    cfg = BotConfig()
    cfg.research_paper_bundle_path = str(bundle_path)
    cfg.research_paper_risk_sizing_enabled = False
    cfg.research_symbol_leverage = {"SOLUSDT": 10}
    cfg.research_paper_components = [payload["component"]]
    risk = RiskEngine(cfg, state_file=tmp_path / "risk_state.json")
    broker = ResearchPaperBroker(tmp_path, risk, project_root=tmp_path)

    idx = pd.date_range("2026-01-01", periods=2, freq="h")
    signal = pd.DataFrame({"open": [100.0], "high": [101.0], "low": [99.0], "close": [100.0]}, index=[idx[0]])
    metadata = {
        "shadow_only": True,
        "component": payload["component"],
        "signal_atr": 1.0,
        "signal_close": 100.0,
        "context_fresh": True,
    }
    queued = broker.process("SOL/USDT", idx[0], signal, {"signal": "SHORT", "metadata": metadata})
    assert queued[0]["event_type"] == "research_paper_signal_queued"

    entry = broker.process(
        "SOL/USDT",
        idx[1],
        pd.DataFrame({"open": [100.0], "high": [101.0], "low": [99.0], "close": [100.0]}, index=[idx[1]]),
        None,
    )[0]
    assert entry["event_type"] == "research_paper_entry"
    assert entry["risk_per_trade"] == 0.005
    assert entry["notional_multiple"] < 1.0
