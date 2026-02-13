# -*- coding: utf-8 -*-
"""
Bot configuration and logging setup.
"""
import json
import logging
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, fields


# Backtest param name → live config field name + optional transform
# Format: backtest_name → (config_name, transform_fn or None)
PARAM_MAP = {
    # Direct matches (same name)
    "adx_threshold_long": ("adx_threshold_long", None),
    "adx_threshold_short": ("adx_threshold_short", None),
    "sl_atr_mult": ("sl_atr_mult", None),
    "tp_atr_mult": ("tp_atr_mult", None),
    "wae_strength_mult": ("wae_strength_mult", None),
    "volume_mult_long": ("volume_mult_long", None),
    "volume_mult_short": ("volume_mult_short", None),
    "rsi_long_max": ("rsi_long_max", None),
    "rsi_short_min": ("rsi_short_min", None),
    "rsi_short_max": ("rsi_short_max", None),
    "min_consecutive_red": ("min_consecutive_red", None),
    "min_consecutive_green": ("min_consecutive_green", None),
    "atr_spike_max": ("atr_spike_max", None),
    "atr_ratio_max_long": ("atr_ratio_max_long", None),
    "adx_slope_max_short": ("adx_slope_max_short", None),
    "partial_size": ("partial_size", None),
    "stale_timeout_bars": ("stale_timeout_bars", None),
    "stale_min_profit": ("stale_min_profit", None),
    # Renamed / scaled params
    "max_bars": ("max_bars_in_trade", lambda v: min(int(v), 24)),  # Cap at 24 (backtest limit)
    "early_bars": ("early_exit_bars", None),
    "early_pnl_threshold": ("early_exit_loss_pct", lambda v: abs(v) / 100),
    "partial_close_pct": ("partial_close_pct", lambda v: v / 100),  # Always pct->decimal
    "breakeven_trigger": ("breakeven_trigger_pct", lambda v: v / 100),
    # Params not yet in optimizer but map names differ — prevent silent ignore
    "retrace_trigger": ("retrace_trigger_pct", lambda v: v / 100),
    "retrace_exit_pct": ("retrace_exit_pct", lambda v: v / 100),
    "trail_start": ("trailing_start_pct", lambda v: v / 100),
}


# =============================================================================
# CONFIGURATION
# =============================================================================
@dataclass
class BotConfig:
    """All bot configuration in one place."""
    # Exchange
    symbol: str = "SOL/USDT"
    symbols: tuple = ("SOL/USDT",)  # Multi-symbol prep (future)
    timeframe: str = "15m"
    leverage: int = 5  # Reduced from 10 for safety
    signal_reversal_exit: bool = True  # Exit on opposing signal
    
    # T3 Moving Average (Trend Direction)
    t3_period: int = 8
    t3_volume_factor: float = 0.7
    
    # ADX (Trend Strength) — OPTIMIZED GENETIC_V2 (+190K%)
    adx_period: int = 14
    adx_threshold_long: int = 10
    adx_threshold_short: float = 10.2259
    
    # Waddah Attar Explosion (WAE)
    wae_sensitivity: int = 150
    wae_fast_ma: int = 20
    wae_slow_ma: int = 40
    wae_bb_period: int = 20
    wae_bb_mult: float = 2.0
    
    # SL/TP (ATR Based) — OPTIMIZED GENETIC_V2 (+190K%)
    atr_period: int = 14
    sl_atr_mult: float = 0.5000
    tp_atr_mult: float = 0.5354
    
    # Risk Management — SAFE TESTING MODE
    risk_per_trade: float = 0.001   # 0.1% per trade (SAFE — override with --risk)
    daily_loss_limit: float = 0.10  # 10% max daily loss
    min_notional: float = 5.0
    size_precision: int = 3  # SOL/USDT decimal places (fetched from exchange at startup if available)
    profit_protection_pct: float = 0.09
    
    # Entry Filters — OPTIMIZED GENETIC_V2 (+190K%)
    volume_mult_long: float = 0.0113
    volume_mult_short: float = 0.1473
    wae_strength_mult: float = 0.1039
    atr_ratio_max_long: float = 4.6913
    atr_ratio_max_short: float = 3.0
    min_consecutive_green: int = 0
    rsi_long_max: float = 98.5447
    rsi_short_min: float = 0.5435
    rsi_short_max: float = 62.7284
    atr_spike_max: float = 4.8757
    adx_slope_max_short: float = 9.9964
    
    # Shared filters (backtest parity)
    min_di_spread: float = 0.0
    adx_max: float = 0.0
    weak_signal_max: int = 0
    rsi_short_min_oversold: float = 0.0
    
    # Loss streak protection
    loss_streak_trades: int = 5
    loss_streak_pnl_pct: float = -22.0
    
    # Dynamic Position Management — OPTIMIZED GENETIC_V2 (+190K%)
    adx_exit_threshold: float = 12.0
    enable_trailing_stop: bool = True
    trailing_atr_mult: float = 1.5
    trailing_start_pct: float = 0.02
    trail_mult_low: float = 1.6
    trail_mult_mid: float = 1.4
    trail_mult_high: float = 1.2
    breakeven_trigger_pct: float = 0.025073
    breakeven_buffer: float = 0.001
    enable_profit_protection: bool = False
    partial_close_pct: float = 0.3000
    partial_size: float = 0.9997
    
    # Early Exit — OPTIMIZED GENETIC_V2 (+190K%)
    early_exit_bars: int = 3
    early_exit_loss_pct: float = 0.041281
    
    # MAX_TIME and RETRACE Exit Rules — OPTIMIZED GENETIC_V2 (+190K%)
    max_bars_in_trade: int = 60
    stale_timeout_bars: int = 6
    stale_min_profit: float = 0.0014
    retrace_trigger_pct: float = 0.03
    retrace_exit_pct: float = 0.05
    
    # Production Safety — v5.0
    max_spread_pct: float = 0.0005
    max_daily_trades: int = 50
    cooldown_bars: int = 2
    max_funding_rate: float = 0.001
    dry_run: bool = True
    
    # Polling
    poll_interval: int = 15
    
    @classmethod
    def load_optimized_params(cls, config_instance: 'BotConfig', json_path: str = None) -> int:
        """Load optimized params from optimization_results.json into config.
        
        Returns number of params overridden.
        """
        if json_path is None:
            json_path = str(Path(__file__).parent.parent.parent / "analysis" / "optimization_results.json")
        
        path = Path(json_path)
        if not path.exists():
            return 0
        
        try:
            data = json.loads(path.read_text(encoding='utf-8'))
            params = data.get('best_params', {})
            timestamp = data.get('timestamp', 'unknown')
            
            valid_fields = {f.name for f in fields(cls)}
            count = 0
            
            for bt_name, value in params.items():
                if bt_name in PARAM_MAP:
                    config_name, transform = PARAM_MAP[bt_name]
                else:
                    config_name, transform = bt_name, None
                
                if config_name not in valid_fields:
                    continue
                
                final_value = transform(value) if transform else value
                
                # Type cast to match dataclass field type
                field_type = next(f.type for f in fields(cls) if f.name == config_name)
                if field_type == 'int':
                    final_value = int(round(final_value))
                elif field_type == 'float':
                    final_value = float(final_value)
                
                # Safety bounds for dangerous params (prevent optimizer from blowing up live)
                SAFE_BOUNDS = {
                    'risk_per_trade': (0.001, 0.15),   # Max 15% per trade
                    'leverage': (1, 10),
                }
                if config_name in SAFE_BOUNDS:
                    lo, hi = SAFE_BOUNDS[config_name]
                    if final_value < lo or final_value > hi:
                        capped = max(lo, min(hi, final_value))
                        logging.getLogger('LiveBotV2').warning(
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
    LOG_DIR / f"botv2_{datetime.now().strftime('%Y%m%d')}.log",
    encoding='utf-8'
)
file_handler.setLevel(logging.DEBUG)
file_handler.setFormatter(logging.Formatter(
    '%(asctime)s | %(levelname)s | %(message)s'
))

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
    LOG_DIR / f"botv2_{datetime.now().strftime('%Y%m%d')}.jsonl",
    encoding='utf-8'
)
json_handler.setLevel(logging.INFO)
json_handler.setFormatter(JSONFormatter())

# Console handler
console_handler = logging.StreamHandler()
console_handler.setLevel(logging.INFO)
console_handler.setFormatter(logging.Formatter('%(levelname)s: %(message)s'))

# Logger
logger = logging.getLogger('LiveBotV2')
logger.setLevel(logging.DEBUG)
if not logger.handlers:
    logger.addHandler(file_handler)
    logger.addHandler(json_handler)
    logger.addHandler(console_handler)
logger.propagate = False

# Trade logger (separate file)
trade_logger = logging.getLogger('TradeLogV2')
if not trade_logger.handlers:
    trade_handler = logging.FileHandler(
        LOG_DIR / f"tradesv2_{datetime.now().strftime('%Y%m%d')}.log",
        encoding='utf-8'
    )
    trade_handler.setFormatter(logging.Formatter('%(asctime)s | %(message)s'))
    trade_logger.addHandler(trade_handler)
trade_logger.setLevel(logging.INFO)

