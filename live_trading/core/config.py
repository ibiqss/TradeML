# -*- coding: utf-8 -*-
"""
Bot configuration and logging setup.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from datetime import datetime, timezone
from dataclasses import dataclass, fields
from typing import Any, Optional

import yaml

from .symbols import normalize_binance_symbol


# Backtest param name → live config field name + optional transform
# Format: backtest_name → (config_name, transform_fn or None)
PARAM_MAP = {
    # SL/TP
    "sl_atr_mult": ("sl_atr_mult", None),
    "tp_atr_mult": ("tp_atr_mult", None),
    # Position management
    "partial_close_pct": ("partial_close_pct", float),
    "partial_size": ("partial_size", None),
    "stale_min_profit": ("stale_min_profit", None),
    "max_bars": ("max_bars_in_trade", lambda v: min(int(v), 48)),
    "stale_timeout_bars": ("stale_timeout_bars", lambda v: int(v)),
    # Params not yet in optimizer but map names differ
    "retrace_trigger": ("retrace_trigger_pct", float),
    "retrace_exit_pct": ("retrace_exit_pct", float),
    "trail_start": ("trailing_start_pct", lambda v: v / 100),
    # Entry quality filters
    "filter_rsi_guard": ("filter_rsi_guard", lambda v: bool(v)),
    "filter_rsi_ob": ("filter_rsi_ob", lambda v: float(v)),
    "filter_rsi_os": ("filter_rsi_os", lambda v: float(v)),
    # Exit enhancements
    "exit_vol_dryup": ("exit_vol_dryup", lambda v: bool(v)),
    "exit_vol_dryup_ratio": ("exit_vol_dryup_ratio", lambda v: float(v)),
    "exit_mom_fade": ("exit_mom_fade", lambda v: bool(v)),
    "exit_mom_fade_threshold": ("exit_mom_fade_threshold", lambda v: float(v)),
    "exit_mom_fade_min_bars": ("exit_mom_fade_min_bars", lambda v: int(v)),
}


# =============================================================================
# CONFIGURATION
# =============================================================================
@dataclass
class BotConfig:
    """All bot configuration in one place."""

    # Exchange
    symbol: str = "SOL/USDT"
    symbols: list = None  # Multi-pair list; defaults to [symbol] if None
    timeframe: str = "15m"
    leverage: int = 10  # Matches GA combo optimization
    signal_reversal_exit: bool = True  # Exit on opposing signal

    # SL/TP (ATR Based)
    atr_period: int = 14
    sl_atr_mult: float = 2.0
    tp_atr_mult: float = 3.0

    # Risk Management
    risk_per_trade: float = 0.02  # 2% per trade (safe default)
    daily_loss_limit: float = 0.05  # 5% max daily loss
    weekly_loss_limit: float = 0.10  # 10% max weekly loss
    max_total_drawdown: float = 0.10  # 10% max ATH drawdown (tighter for compound)
    min_notional: float = 5.0
    commission_rate: float = 0.0004  # Binance futures taker fee (0.04%)
    size_precision: int = 3

    # Loss streak protection
    loss_streak_trades: int = (
        3  # 3 losses → 2h pause (backtest parity: scoring.FIXED_PARAMS)
    )
    loss_streak_pnl_pct: float = -22.0

    # Dynamic Position Management
    adx_exit_threshold: float = 12.0
    enable_trailing_stop: bool = True
    trailing_atr_mult: float = 1.5
    trailing_start_pct: float = 0.02
    trail_mult_low: float = 1.6
    trail_mult_mid: float = 1.4
    trail_mult_high: float = 1.2
    partial_close_pct: float = 2.2  # percent threshold, backtest parity
    partial_size: float = 0.5  # 50% partial

    # MAX_TIME and RETRACE Exit Rules — from optimizer + fixed
    max_bars_in_trade: int = 21  # Backtest parity (overridden by combo_max_bars)
    stale_timeout_bars: int = 5  # 5 bars (from optimizer)
    stale_min_profit: float = 0.01  # 1% (fixed param)
    retrace_trigger_pct: float = 3.0  # percent threshold
    retrace_exit_pct: float = 5.0  # percent threshold

    # Entry quality filters (from Optuna optimizer)
    filter_rsi_guard: bool = True
    filter_rsi_ob: float = 75.0  # Overbought threshold
    filter_rsi_os: float = 35.0  # Oversold threshold

    # Exit enhancements (from Optuna optimizer)
    exit_vol_dryup: bool = True
    exit_vol_dryup_ratio: float = 0.4
    exit_mom_fade: bool = True
    exit_mom_fade_threshold: float = 0.005
    exit_mom_fade_min_bars: int = 18

    # Production Safety — v5.0
    max_spread_pct: float = 0.0005
    max_daily_trades: int = 50
    cooldown_bars: int = 5  # Matches GA combo cooldown
    max_funding_rate: float = 0.001
    dry_run: bool = False

    # Polling
    poll_interval: int = 15

    # Data pipeline
    use_websocket: bool = True
    ws_url: str = "wss://fstream.binance.com/ws"
    ws_stale_seconds: int = 90
    rest_refresh_seconds: int = 45
    candle_fetch_limit: int = (
        1500  # Binance single-request cap, matches live warmup gate
    )
    data_skew_guard_enabled: bool = True
    data_skew_max_bps: float = 15.0
    data_skew_max_age_seconds: int = 1800
    market_context_enabled: bool = True
    market_context_depth_levels: int = 5
    market_context_depth_interval_ms: int = 100
    market_context_gate_enabled: bool = False
    market_context_max_age_seconds: int = 10
    market_context_max_spread_bps: float = 8.0
    market_context_min_imbalance: float = 0.05
    market_context_require_delta: bool = True
    market_context_require_vwap: bool = True
    balance_sync_interval: int = 30
    position_sync_interval: int = 15

    # Strategy routing
    strategy_mode: str = "indicator_combo"  # GA-discovered combo strategy
    strategy_rules_path: str = "strategies/active/active.json"
    strategy_require_active: bool = True

    # ML rollout controls
    ml_shadow_mode: bool = False  # ml_rules module removed — disabled
    ml_shadow_strategy: str = ""  # Set to active strategy name to enable shadow mode
    ml_min_confidence: float = 0.55

    # Auto strategy discovery (model self-build)
    auto_strategy_discovery: bool = True
    discovery_interval_minutes: int = 360
    discovery_initial_delay_seconds: int = 60
    discovery_min_bars: int = 3000
    discovery_train_days: int = 90
    discovery_test_days: int = 30
    discovery_forward_bars: int = 6
    discovery_threshold_pct: float = 0.3
    discovery_top_n_features: int = 8
    discovery_min_rules: int = 3

    # Portfolio risk controls (phase-5 prep)
    max_positions: int = 1
    max_total_exposure_pct: float = 0.95
    max_symbol_exposure_pct: float = 0.95
    max_long_exposure_pct: float = 0.95
    max_short_exposure_pct: float = 0.95
    enable_correlation_throttle: bool = True
    max_positions_per_correlation_group: int = 1
    correlation_groups: list = None  # e.g. [["SOLUSDT", "ETHUSDT"]]

    @classmethod
    def from_project_config(
        cls,
        project_root: Optional[Path] = None,
        dry_run_override: Optional[bool] = None,
    ) -> "BotConfig":
        """Load BotConfig from config/*.yaml with safe defaults.

        YAML is optional. Missing files/keys keep dataclass defaults.
        """
        cfg = cls()
        root = project_root or Path(__file__).parent.parent.parent
        config_dir = root / "config"

        def _read_yaml(path: Path) -> dict[str, Any]:
            if not path.exists():
                return {}
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = yaml.safe_load(f) or {}
                return data if isinstance(data, dict) else {}
            except Exception as e:
                logging.getLogger("LiveBotV2").warning(
                    f"Config load failed ({path.name}): {e}"
                )
                return {}

        settings = _read_yaml(config_dir / "settings.yaml")
        risk = _read_yaml(config_dir / "risk.yaml")
        exchanges = _read_yaml(config_dir / "exchanges.yaml")

        trading_cfg = settings.get("trading", {}) if isinstance(settings, dict) else {}
        if isinstance(trading_cfg, dict):
            if "symbol" in trading_cfg:
                cfg.symbol = str(trading_cfg["symbol"])
            if "default_timeframe" in trading_cfg:
                cfg.timeframe = str(trading_cfg["default_timeframe"])
            if "leverage" in trading_cfg:
                cfg.leverage = int(trading_cfg["leverage"])
            if "dry_run" in trading_cfg:
                cfg.dry_run = bool(trading_cfg["dry_run"])

        dashboard_cfg = (
            settings.get("dashboard", {}) if isinstance(settings, dict) else {}
        )
        if isinstance(dashboard_cfg, dict) and "auto_refresh" in dashboard_cfg:
            try:
                cfg.poll_interval = max(3, int(dashboard_cfg["auto_refresh"]))
            except Exception:
                pass

        data_cfg = settings.get("data", {}) if isinstance(settings, dict) else {}
        if isinstance(data_cfg, dict):
            if "ws_stale_seconds" in data_cfg:
                cfg.ws_stale_seconds = int(data_cfg["ws_stale_seconds"])
            if "rest_refresh_seconds" in data_cfg:
                cfg.rest_refresh_seconds = int(data_cfg["rest_refresh_seconds"])
            if "candle_fetch_limit" in data_cfg:
                cfg.candle_fetch_limit = int(data_cfg["candle_fetch_limit"])
            if "data_skew_guard_enabled" in data_cfg:
                cfg.data_skew_guard_enabled = bool(data_cfg["data_skew_guard_enabled"])
            if "data_skew_max_bps" in data_cfg:
                cfg.data_skew_max_bps = float(data_cfg["data_skew_max_bps"])
            if "data_skew_max_age_seconds" in data_cfg:
                cfg.data_skew_max_age_seconds = int(
                    data_cfg["data_skew_max_age_seconds"]
                )
            if "market_context_enabled" in data_cfg:
                cfg.market_context_enabled = bool(data_cfg["market_context_enabled"])
            if "market_context_depth_levels" in data_cfg:
                cfg.market_context_depth_levels = int(
                    data_cfg["market_context_depth_levels"]
                )
            if "market_context_depth_interval_ms" in data_cfg:
                cfg.market_context_depth_interval_ms = int(
                    data_cfg["market_context_depth_interval_ms"]
                )
            if "market_context_gate_enabled" in data_cfg:
                cfg.market_context_gate_enabled = bool(
                    data_cfg["market_context_gate_enabled"]
                )
            if "market_context_max_age_seconds" in data_cfg:
                cfg.market_context_max_age_seconds = int(
                    data_cfg["market_context_max_age_seconds"]
                )
            if "market_context_max_spread_bps" in data_cfg:
                cfg.market_context_max_spread_bps = float(
                    data_cfg["market_context_max_spread_bps"]
                )
            if "market_context_min_imbalance" in data_cfg:
                cfg.market_context_min_imbalance = float(
                    data_cfg["market_context_min_imbalance"]
                )
            if "market_context_require_delta" in data_cfg:
                cfg.market_context_require_delta = bool(
                    data_cfg["market_context_require_delta"]
                )
            if "market_context_require_vwap" in data_cfg:
                cfg.market_context_require_vwap = bool(
                    data_cfg["market_context_require_vwap"]
                )

        strategy_cfg = (
            settings.get("strategy", {}) if isinstance(settings, dict) else {}
        )
        if isinstance(strategy_cfg, dict):
            if "mode" in strategy_cfg:
                cfg.strategy_mode = str(strategy_cfg["mode"])
            if "strategy_rules_path" in strategy_cfg:
                cfg.strategy_rules_path = str(strategy_cfg["strategy_rules_path"])
            if "strategy_require_active" in strategy_cfg:
                cfg.strategy_require_active = bool(
                    strategy_cfg["strategy_require_active"]
                )
            if "auto_discovery" in strategy_cfg:
                cfg.auto_strategy_discovery = bool(strategy_cfg["auto_discovery"])
            if "discovery_interval_minutes" in strategy_cfg:
                cfg.discovery_interval_minutes = int(
                    strategy_cfg["discovery_interval_minutes"]
                )
            if "discovery_initial_delay_seconds" in strategy_cfg:
                cfg.discovery_initial_delay_seconds = int(
                    strategy_cfg["discovery_initial_delay_seconds"]
                )
            if "discovery_min_bars" in strategy_cfg:
                cfg.discovery_min_bars = int(strategy_cfg["discovery_min_bars"])
            if "discovery_train_days" in strategy_cfg:
                cfg.discovery_train_days = int(strategy_cfg["discovery_train_days"])
            if "discovery_test_days" in strategy_cfg:
                cfg.discovery_test_days = int(strategy_cfg["discovery_test_days"])
            if "discovery_forward_bars" in strategy_cfg:
                cfg.discovery_forward_bars = int(strategy_cfg["discovery_forward_bars"])
            if "discovery_threshold_pct" in strategy_cfg:
                cfg.discovery_threshold_pct = float(
                    strategy_cfg["discovery_threshold_pct"]
                )
            if "discovery_top_n_features" in strategy_cfg:
                cfg.discovery_top_n_features = int(
                    strategy_cfg["discovery_top_n_features"]
                )
            if "discovery_min_rules" in strategy_cfg:
                cfg.discovery_min_rules = int(strategy_cfg["discovery_min_rules"])
            if "ml_shadow_mode" in strategy_cfg:
                cfg.ml_shadow_mode = bool(strategy_cfg["ml_shadow_mode"])
            if "ml_shadow_strategy" in strategy_cfg:
                cfg.ml_shadow_strategy = str(strategy_cfg["ml_shadow_strategy"])
            if "ml_min_confidence" in strategy_cfg:
                cfg.ml_min_confidence = float(strategy_cfg["ml_min_confidence"])

        risk_pos = risk.get("position_sizing", {}) if isinstance(risk, dict) else {}
        if isinstance(risk_pos, dict) and "risk_per_trade" in risk_pos:
            cfg.risk_per_trade = float(risk_pos["risk_per_trade"])

        position_limits = (
            risk.get("position_limits", {}) if isinstance(risk, dict) else {}
        )
        if isinstance(position_limits, dict):
            if "max_positions" in position_limits:
                cfg.max_positions = int(position_limits["max_positions"])
            if "symbols" in position_limits:
                raw_symbols = position_limits["symbols"]
                if isinstance(raw_symbols, list) and len(raw_symbols) > 0:
                    cfg.symbols = [str(s) for s in raw_symbols]

        risk_sl = risk.get("stop_loss", {}) if isinstance(risk, dict) else {}
        if isinstance(risk_sl, dict) and "sl_atr_mult" in risk_sl:
            cfg.sl_atr_mult = float(risk_sl["sl_atr_mult"])

        risk_tp = risk.get("take_profit", {}) if isinstance(risk, dict) else {}
        if isinstance(risk_tp, dict):
            if "tp_atr_mult" in risk_tp:
                cfg.tp_atr_mult = float(risk_tp["tp_atr_mult"])
            if "partial_close_pct" in risk_tp:
                cfg.partial_close_pct = float(risk_tp["partial_close_pct"])
            if "partial_size" in risk_tp:
                cfg.partial_size = float(risk_tp["partial_size"])

        risk_dd = risk.get("drawdown", {}) if isinstance(risk, dict) else {}
        if isinstance(risk_dd, dict):
            if "max_daily_drawdown" in risk_dd:
                cfg.daily_loss_limit = float(risk_dd["max_daily_drawdown"])
            if "max_weekly_drawdown" in risk_dd:
                cfg.weekly_loss_limit = float(risk_dd["max_weekly_drawdown"])
            if "max_total_drawdown" in risk_dd:
                cfg.max_total_drawdown = float(risk_dd["max_total_drawdown"])

        exposure_cfg = risk.get("exposure", {}) if isinstance(risk, dict) else {}
        if isinstance(exposure_cfg, dict):
            if "max_total_exposure" in exposure_cfg:
                cfg.max_total_exposure_pct = float(exposure_cfg["max_total_exposure"])
            if "max_long_exposure" in exposure_cfg:
                cfg.max_long_exposure_pct = float(exposure_cfg["max_long_exposure"])
            if "max_short_exposure" in exposure_cfg:
                cfg.max_short_exposure_pct = float(exposure_cfg["max_short_exposure"])
            if "enable_correlation_throttle" in exposure_cfg:
                cfg.enable_correlation_throttle = bool(
                    exposure_cfg["enable_correlation_throttle"]
                )
            if "max_positions_per_correlation_group" in exposure_cfg:
                cfg.max_positions_per_correlation_group = int(
                    exposure_cfg["max_positions_per_correlation_group"]
                )
            if "correlation_groups" in exposure_cfg:
                raw_groups = exposure_cfg["correlation_groups"]
                if isinstance(raw_groups, list):
                    norm_groups = []
                    for g in raw_groups:
                        if isinstance(g, list) and len(g) >= 2:
                            norm_groups.append(
                                [normalize_binance_symbol(str(x)) for x in g]
                            )
                    if norm_groups:
                        cfg.correlation_groups = norm_groups

        binance_cfg = (
            exchanges.get("binance", {}) if isinstance(exchanges, dict) else {}
        )
        if isinstance(binance_cfg, dict) and "ws_url" in binance_cfg:
            cfg.ws_url = str(binance_cfg["ws_url"])

        if dry_run_override is not None:
            cfg.dry_run = dry_run_override

        # Safety clamps for live compatibility
        cfg.risk_per_trade = max(0.001, min(float(cfg.risk_per_trade), 0.10))
        cfg.weekly_loss_limit = max(0.01, min(float(cfg.weekly_loss_limit), 0.20))
        cfg.leverage = max(1, min(int(cfg.leverage), 20))
        cfg.poll_interval = max(3, int(cfg.poll_interval))
        cfg.rest_refresh_seconds = max(5, int(cfg.rest_refresh_seconds))
        cfg.ws_stale_seconds = max(15, int(cfg.ws_stale_seconds))
        cfg.candle_fetch_limit = max(200, int(cfg.candle_fetch_limit))
        cfg.data_skew_max_bps = max(0.1, min(float(cfg.data_skew_max_bps), 100.0))
        cfg.data_skew_max_age_seconds = max(30, int(cfg.data_skew_max_age_seconds))
        cfg.market_context_depth_levels = (
            10 if int(cfg.market_context_depth_levels) >= 10 else 5
        )
        cfg.market_context_depth_interval_ms = (
            100 if int(cfg.market_context_depth_interval_ms) <= 100 else 250
        )
        cfg.market_context_max_age_seconds = max(
            1, int(cfg.market_context_max_age_seconds)
        )
        cfg.market_context_max_spread_bps = max(
            0.1, min(float(cfg.market_context_max_spread_bps), 100.0)
        )
        cfg.market_context_min_imbalance = max(
            0.0, min(float(cfg.market_context_min_imbalance), 0.95)
        )
        cfg.balance_sync_interval = max(5, int(cfg.balance_sync_interval))
        cfg.position_sync_interval = max(3, int(cfg.position_sync_interval))
        cfg.ml_min_confidence = max(0.0, min(float(cfg.ml_min_confidence), 1.0))
        cfg.max_positions = max(1, int(cfg.max_positions))
        cfg.max_total_exposure_pct = max(
            0.1, min(float(cfg.max_total_exposure_pct), 1.5)
        )
        cfg.max_symbol_exposure_pct = max(
            0.1, min(float(cfg.max_symbol_exposure_pct), 1.5)
        )
        cfg.max_long_exposure_pct = max(0.1, min(float(cfg.max_long_exposure_pct), 1.5))
        cfg.max_short_exposure_pct = max(
            0.1, min(float(cfg.max_short_exposure_pct), 1.5)
        )
        cfg.max_positions_per_correlation_group = max(
            1, int(cfg.max_positions_per_correlation_group)
        )
        cfg.discovery_interval_minutes = max(5, int(cfg.discovery_interval_minutes))
        cfg.discovery_initial_delay_seconds = max(
            0, int(cfg.discovery_initial_delay_seconds)
        )
        cfg.discovery_min_bars = max(1000, int(cfg.discovery_min_bars))
        cfg.discovery_train_days = max(10, int(cfg.discovery_train_days))
        cfg.discovery_test_days = max(5, int(cfg.discovery_test_days))
        cfg.discovery_forward_bars = max(1, int(cfg.discovery_forward_bars))
        cfg.discovery_threshold_pct = max(
            0.05, min(float(cfg.discovery_threshold_pct), 5.0)
        )
        cfg.discovery_top_n_features = max(
            3, min(int(cfg.discovery_top_n_features), 30)
        )
        cfg.discovery_min_rules = max(
            1, min(int(cfg.discovery_min_rules), cfg.discovery_top_n_features)
        )

        return cfg

    @classmethod
    def load_optimized_params(
        cls, config_instance: "BotConfig", json_path: Optional[str] = None
    ) -> int:
        """Load optimized params from optimization_results.json into config.

        Returns number of params overridden.
        """
        json_path_str = json_path
        if json_path_str is None:
            json_path_str = str(
                Path(__file__).parent.parent.parent
                / "analysis"
                / "optimization_results.json"
            )

        path = Path(json_path_str)
        if not path.exists():
            return 0

        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            params = data.get("best_params", {})
            timestamp = data.get("timestamp", "unknown")

            valid_fields = {f.name for f in fields(cls)}
            count = 0

            for bt_name, value in params.items():
                # Special: unified volume_mult → split into long/short
                if bt_name == "volume_mult":
                    for vname in ("volume_mult_long", "volume_mult_short"):
                        if vname in valid_fields:
                            setattr(config_instance, vname, float(value))
                            count += 1
                    continue

                if bt_name in PARAM_MAP:
                    mapping = PARAM_MAP[bt_name]
                    if mapping is None:
                        continue  # Handled specially above
                    config_name, transform = mapping
                else:
                    config_name, transform = bt_name, None

                if config_name not in valid_fields:
                    continue

                final_value = transform(value) if transform else value

                # Type cast to match dataclass field type
                field_type = next(f.type for f in fields(cls) if f.name == config_name)
                if field_type is int:
                    final_value = int(round(final_value))
                elif field_type is float:
                    final_value = float(final_value)

                # Safety bounds for dangerous params (prevent optimizer from blowing up live)
                SAFE_BOUNDS = {
                    "risk_per_trade": (0.001, 0.05),  # Max 5% per trade
                    "leverage": (1, 10),
                }
                if config_name in SAFE_BOUNDS:
                    lo, hi = SAFE_BOUNDS[config_name]
                    if final_value < lo or final_value > hi:
                        capped = max(lo, min(hi, final_value))
                        logging.getLogger("LiveBotV2").warning(
                            f"SAFETY CAP: {config_name} = {final_value} -> {capped} (bounds: {lo}-{hi})"
                        )
                        final_value = capped

                setattr(config_instance, config_name, final_value)
                count += 1

            return count
        except Exception:
            return 0


# =============================================================================
# LOGGING
# =============================================================================
LOG_DIR = Path(__file__).parent.parent.parent / "logs"
LOG_DIR.mkdir(exist_ok=True)

# File handler (human-readable)
file_handler = logging.FileHandler(
    LOG_DIR / f"botv2_{datetime.now().strftime('%Y%m%d')}.log", encoding="utf-8"
)
file_handler.setLevel(logging.DEBUG)
file_handler.setFormatter(
    logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
)


# JSON structured log handler (machine-parseable for dashboard)
class JSONFormatter(logging.Formatter):
    """Format log records as JSON for structured log parsing."""

    def format(self, record):
        import json as _json

        entry = {
            "ts": self.formatTime(record),
            "level": record.levelname,
            "msg": record.getMessage(),
            "module": record.module,
        }
        return _json.dumps(entry, ensure_ascii=False)


json_handler = logging.FileHandler(
    LOG_DIR / f"botv2_{datetime.now().strftime('%Y%m%d')}.jsonl", encoding="utf-8"
)
json_handler.setLevel(logging.INFO)
json_handler.setFormatter(JSONFormatter())

# Console handler
console_handler = logging.StreamHandler()
console_handler.setLevel(logging.INFO)
console_handler.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))

# =========================================================================
# LOGGING — Standard Levels:
#   DEBUG   : routine ops (fill verify, position check, bar count, cancel ok)
#   INFO    : significant events (new candle, signal, entry, exit, SL update,
#             balance sync, daily/weekly reset, startup config)
#   WARNING : unexpected but safe (retry, spread wide, skew, SL not found)
#   ERROR   : failures (order fail, API error, state corruption)
#   CRITICAL: position at risk (SL missing, unprotected, catastrophic)
#
#   trade_logger (separate file): structured entry/exit/trailing records only
# =========================================================================
logger = logging.getLogger("LiveBotV2")
logger.setLevel(logging.DEBUG)
if not logger.handlers:
    logger.addHandler(file_handler)
    logger.addHandler(json_handler)
    logger.addHandler(console_handler)
logger.propagate = False

# Trade logger (separate file)
trade_logger = logging.getLogger("TradeLogV2")
if not trade_logger.handlers:
    trade_handler = logging.FileHandler(
        LOG_DIR / f"tradesv2_{datetime.now().strftime('%Y%m%d')}.log", encoding="utf-8"
    )
    trade_handler.setFormatter(logging.Formatter("%(asctime)s | %(message)s"))
    trade_logger.addHandler(trade_handler)
trade_logger.setLevel(logging.INFO)
