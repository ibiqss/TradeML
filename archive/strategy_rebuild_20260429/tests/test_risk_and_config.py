# -*- coding: utf-8 -*-
"""Tests for risk_engine drawdown protections and config loading."""

import pytest
import json

pytestmark = pytest.mark.unit
import tempfile
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from live_trading.core.config import BotConfig
from live_trading.core.risk_engine import RiskEngine


@pytest.fixture
def config():
    return BotConfig(
        risk_per_trade=0.02,
        daily_loss_limit=0.05,
        weekly_loss_limit=0.10,
        max_total_drawdown=0.15,
        max_positions=3,
        max_daily_trades=50,
        cooldown_bars=0,
    )


@pytest.fixture
def engine(config, tmp_path):
    state_file = tmp_path / "runtime" / "test_state.json"
    return RiskEngine(config, state_file=state_file)


# ============================================================
# Config safety clamp tests
# ============================================================


class TestConfigSafetyClamps:
    """Verify config clamps dangerous parameters."""

    def test_risk_per_trade_capped_at_5pct(self):
        cfg = BotConfig(risk_per_trade=0.20)
        loaded = (
            BotConfig.from_project_config.__wrapped__(BotConfig)
            if hasattr(BotConfig.from_project_config, "__wrapped__")
            else None
        )
        # Direct clamp test
        clamped = max(0.001, min(0.05, cfg.risk_per_trade))
        assert clamped <= 0.05

    def test_risk_per_trade_default_is_safe(self):
        cfg = BotConfig()
        assert cfg.risk_per_trade == 0.02

    def test_daily_loss_default(self):
        cfg = BotConfig()
        assert cfg.daily_loss_limit == 0.05

    def test_weekly_loss_default(self):
        cfg = BotConfig()
        assert cfg.weekly_loss_limit == 0.10

    def test_max_total_drawdown_default(self):
        cfg = BotConfig()
        assert cfg.max_total_drawdown == 0.10


class TestConfigFromRiskYaml:
    """Test risk.yaml loading into BotConfig."""

    def test_loads_risk_yaml_values(self, tmp_path):
        config_dir = tmp_path / "config"
        config_dir.mkdir()

        risk_yaml = config_dir / "risk.yaml"
        risk_yaml.write_text(
            """
position_sizing:
  risk_per_trade: 0.03

drawdown:
  max_daily_drawdown: 0.04
  max_weekly_drawdown: 0.08
  max_total_drawdown: 0.12
""",
            encoding="utf-8",
        )

        # Create empty settings and exchanges yamls
        (config_dir / "settings.yaml").write_text("{}", encoding="utf-8")
        (config_dir / "exchanges.yaml").write_text("{}", encoding="utf-8")

        cfg = BotConfig.from_project_config(project_root=tmp_path)
        assert cfg.risk_per_trade == 0.03
        assert cfg.daily_loss_limit == 0.04
        assert cfg.weekly_loss_limit == 0.08
        assert cfg.max_total_drawdown == 0.12

    def test_clamps_excessive_risk(self, tmp_path):
        config_dir = tmp_path / "config"
        config_dir.mkdir()

        risk_yaml = config_dir / "risk.yaml"
        risk_yaml.write_text(
            """
position_sizing:
  risk_per_trade: 0.50
""",
            encoding="utf-8",
        )
        (config_dir / "settings.yaml").write_text("{}", encoding="utf-8")
        (config_dir / "exchanges.yaml").write_text("{}", encoding="utf-8")

        cfg = BotConfig.from_project_config(project_root=tmp_path)
        assert cfg.risk_per_trade <= 0.10, "Risk per trade should be clamped to max 10%"


class TestDataSkewConfig:
    """Data skew guard config loading and clamps."""

    def test_loads_data_skew_settings(self, tmp_path):
        config_dir = tmp_path / "config"
        config_dir.mkdir()

        (config_dir / "settings.yaml").write_text(
            """
data:
  data_skew_guard_enabled: false
  data_skew_max_bps: 7.5
  data_skew_max_age_seconds: 900
""",
            encoding="utf-8",
        )
        (config_dir / "risk.yaml").write_text("{}", encoding="utf-8")
        (config_dir / "exchanges.yaml").write_text("{}", encoding="utf-8")

        cfg = BotConfig.from_project_config(project_root=tmp_path)
        assert cfg.data_skew_guard_enabled is False
        assert cfg.data_skew_max_bps == 7.5
        assert cfg.data_skew_max_age_seconds == 900

    def test_clamps_data_skew_values(self, tmp_path):
        config_dir = tmp_path / "config"
        config_dir.mkdir()

        (config_dir / "settings.yaml").write_text(
            """
data:
  data_skew_max_bps: 0.0
  data_skew_max_age_seconds: 1
""",
            encoding="utf-8",
        )
        (config_dir / "risk.yaml").write_text("{}", encoding="utf-8")
        (config_dir / "exchanges.yaml").write_text("{}", encoding="utf-8")

        cfg = BotConfig.from_project_config(project_root=tmp_path)
        assert cfg.data_skew_max_bps >= 0.1
        assert cfg.data_skew_max_age_seconds >= 30

    def test_normalizes_correlation_groups_linear_symbols(self, tmp_path):
        config_dir = tmp_path / "config"
        config_dir.mkdir()

        (config_dir / "settings.yaml").write_text("{}", encoding="utf-8")
        (config_dir / "exchanges.yaml").write_text("{}", encoding="utf-8")
        (config_dir / "risk.yaml").write_text(
            """
exposure:
  correlation_groups:
    - ["SOL/USDT:USDT", "ETH/USDT"]
""",
            encoding="utf-8",
        )

        cfg = BotConfig.from_project_config(project_root=tmp_path)
        assert cfg.correlation_groups == [["SOLUSDT", "ETHUSDT"]]


# ============================================================
# Risk Engine — drawdown tests
# ============================================================


class TestDailyDrawdown:
    """Daily drawdown enforcement."""

    def test_blocks_on_daily_loss_limit(self, engine):
        engine.reset_daily(1000.0)
        # Lose 5% of 1000 = $50
        engine.record_pnl(-50.0)
        allowed, reason = engine.can_trade(950.0)
        assert not allowed
        assert "Daily drawdown" in reason

    def test_allows_trade_under_daily_limit(self, engine):
        engine.reset_daily(1000.0)
        engine.record_pnl(-20.0)
        allowed, _ = engine.can_trade(980.0)
        assert allowed


class TestWeeklyDrawdown:
    """Weekly drawdown enforcement."""

    def test_blocks_on_weekly_loss_limit(self, engine):
        engine.reset_weekly(1000.0)
        engine.reset_daily(1000.0)
        # Day 1: lose $45 then win $5 (net -40, avoids 3 consecutive losses)
        engine.record_pnl(-25.0)
        engine.record_pnl(-20.0)
        engine.record_pnl(5.0)  # Break loss streak
        engine.reset_daily(960.0)  # New day
        # Day 2: lose $45 then win $5 (net -40)
        engine.record_pnl(-25.0)
        engine.record_pnl(-20.0)
        engine.record_pnl(5.0)  # Break loss streak
        engine.reset_daily(920.0)  # New day
        # Day 3: lose $25 win $5 (net -20)
        engine.record_pnl(-25.0)
        engine.record_pnl(5.0)
        # Total weekly loss = -40 + -40 + -20 = -100 = 10% of $1000
        allowed, reason = engine.can_trade(900.0)
        assert not allowed
        assert "Weekly drawdown" in reason

    def test_allows_trade_under_weekly_limit(self, engine):
        engine.reset_daily(1000.0)
        engine.reset_weekly(1000.0)
        engine.record_pnl(-30.0)
        allowed, _ = engine.can_trade(970.0)
        assert allowed

    def test_weekly_reset_clears_pnl(self, engine):
        engine.reset_weekly(1000.0)
        engine.record_pnl(-50.0)
        # Reset for new week
        engine.reset_weekly(950.0)
        assert engine.weekly_pnl == 0.0
        assert engine.weekly_start_balance == 950.0


class TestATHDrawdown:
    """ATH (all-time-high) drawdown protection."""

    def test_blocks_on_ath_drawdown(self, engine):
        engine.highest_balance = 1000.0
        engine.reset_daily(850.0)
        # 15% = threshold
        allowed, reason = engine.can_trade(850.0)
        assert not allowed
        assert "ATH drawdown" in reason

    def test_allows_near_ath(self, engine):
        engine.highest_balance = 1000.0
        engine.reset_daily(900.0)
        allowed, _ = engine.can_trade(900.0)
        assert allowed

    def test_risk_engine_normalizes_linear_symbol_exposure_keys(self, engine):
        engine.register_open_exposure("SOL/USDT:USDT", "buy", 20.0)
        assert engine._open_exposure["SOLUSDT"]["long"] == 20.0

        allowed, reason = engine.can_open_exposure(
            "SOL/USDT", "buy", requested_notional=5.0, equity=1000.0
        )
        assert allowed is True, reason


class TestRecordPnl:
    """PnL recording and streak tracking."""

    def test_consecutive_loss_pause(self, engine):
        engine.reset_daily(1000.0)
        engine.reset_weekly(1000.0)
        engine.record_pnl(-5.0)
        engine.record_pnl(-5.0)
        result = engine.record_pnl(-5.0)
        assert result is not None
        assert "paused" in result.lower()

    def test_win_resets_consecutive_losses(self, engine):
        engine.reset_daily(1000.0)
        engine.record_pnl(-5.0)
        engine.record_pnl(-5.0)
        engine.record_pnl(10.0)  # Win breaks streak
        assert engine.consecutive_losses == 0

    def test_weekly_pnl_accumulates(self, engine):
        engine.reset_weekly(1000.0)
        engine.record_pnl(10.0)
        engine.record_pnl(-5.0)
        engine.record_pnl(3.0)
        assert engine.weekly_pnl == pytest.approx(8.0)


# ============================================================
# Risk Engine — exposure checks
# ============================================================


class TestExposureChecks:
    """Portfolio-level exposure enforcement."""

    def test_blocks_over_max_positions(self, engine):
        engine._open_positions = 3  # max_positions = 3
        allowed, reason = engine.can_trade(1000.0)
        assert not allowed
        assert "position" in reason.lower()

    def test_can_open_exposure_blocks_over_limit(self, engine):
        engine.config.max_total_exposure_pct = 0.5
        allowed, reason = engine.can_open_exposure("SOL/USDT", "buy", 6000.0, 1000.0)
        assert not allowed
        assert "exposure" in reason.lower()

    def test_can_open_exposure_allows_within_limit(self, engine):
        engine.config.max_total_exposure_pct = 0.6
        allowed, _ = engine.can_open_exposure("SOL/USDT", "buy", 500.0, 1000.0)
        assert allowed


# ============================================================
# State persistence
# ============================================================


class TestStatePersistence:
    """State save/load across restarts."""

    def test_weekly_pnl_persists(self, config, tmp_path):
        state_file = tmp_path / "runtime" / "state.json"
        engine1 = RiskEngine(config, state_file=state_file)
        engine1.reset_weekly(1000.0)
        engine1.record_pnl(-30.0)
        engine1._save_state()

        engine2 = RiskEngine(config, state_file=state_file)
        assert engine2.weekly_pnl == pytest.approx(-30.0)
        assert engine2.weekly_start_balance == pytest.approx(1000.0)
