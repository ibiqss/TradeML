"""
Live Trading Bot - Production Grade (Multi-TF Edition)

Full integration of all trading modules:
- Multi-timeframe analysis (1m, 3m, 5m)
- Multiple strategies (Momentum, Mean-Reversion, Breakout)
- Position lifecycle management
- Market regime detection
- Execution safety checks
- Trade quality scoring
- Risk guards
"""

import asyncio
import sys
from pathlib import Path
from datetime import datetime, timedelta

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

# Core components
from live_trading.exchange.websocket_feed import BinanceWebSocket
from live_trading.exchange.order_executor import LiveOrderExecutor, OrderSide
from live_trading.multi_tf_manager import MultiTimeframeWebSocket, MultiTimeframeManager

# Position management
from live_trading.positions.trade_lifecycle import (
    PositionLifecycleManager, ManagedPosition, TradeState, ExitReason
)

# Regime detection
from live_trading.regime.regime_detector import (
    RegimeDetector, MarketRegime, RegimeAnalysis
)

# Execution safety
from live_trading.execution.safety_checks import ExecutionSafetyChecker

# Quality scoring
from live_trading.scoring.quality_scorer import QualityScorer, TradeMetadata

# Risk guards
from live_trading.risk.risk_guards import RiskGuards, RiskAction
from live_trading.risk.correlation_manager import CorrelationManager, CorrelationConfig

# Monitoring
from live_trading.monitoring.telegram_alerts import TelegramAlert
from live_trading.monitoring.trade_logger import TradeLogger

# Strategy - Multi-TF
from core_strategy.strategy_selector import StrategySelector, create_strategy_selector
from core_strategy.strategies import TradeSignal, TradeSetup
from core_strategy.strategy_tracker import get_strategy_tracker

# Legacy single-TF strategy (fallback)
from core_strategy.core_system import SqueezeBreakoutCore

# ML
from ml.ml_regime_classifier import MLRegimeClassifier
from ml.signal_confidence_scorer import SignalConfidenceScorer
from ml.online_learning import OnlineLearner, TradeFeatures

# Data Validation
from data.update_historical import DataValidator

# Market Microstructure
from analysis.market_microstructure import MarketMicrostructure

# Phase 8: Advanced Features
from live_trading.risk.kelly_sizer import get_kelly_sizer
from live_trading.monitoring.slippage_tracker import get_slippage_tracker

# Phase 9: Complete Module Integration
from ml.model_monitor import ProductionModelMonitor
from ml.feature_pipeline import FeaturePipeline
from ml.ensemble_scorer import EnsembleSignalScorer
from ml.walk_forward import ModelRetrainer
from analysis.monte_carlo import MonteCarloSimulator
from analysis.trade_analytics import TradeAnalytics
from analysis.no_trade_analyzer import NoTradeAnalyzer

import pandas as pd
from datetime import datetime
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s'
)
logger = logging.getLogger(__name__)


class ProductionTradingBot:
    """
    Production-grade trading bot.
    
    Features:
    - Trade lifecycle: partial TP, break-even, trailing
    - Regime awareness: trend/range/volatility detection
    - Execution safety: candle quality, liquidity
    - Quality scoring: minimum 60 score to trade
    - Risk guards: daily limits, kill-switch
    """
    
    def __init__(
        self,
        api_key: str,
        api_secret: str,
        telegram_token: str,
        telegram_chat_id: str,
        symbols: list,
        testnet: bool = True,
        demo_trading: bool = True,  # Binance demo trading mode
    ):
        self.symbols = symbols
        self.testnet = testnet
        self.demo_trading = demo_trading
        self.intervals = ["1m", "3m", "5m"]  # Multi-TF support
        
        # Core components
        self.executor = LiveOrderExecutor(api_key, api_secret, testnet=testnet, demo_trading=demo_trading)
        self.telegram = TelegramAlert(telegram_token, telegram_chat_id)
        self.trade_logger = TradeLogger()
        
        # Multi-TF Strategy Selector
        self.strategy_selector = create_strategy_selector(self.intervals)
        self.legacy_strategy = SqueezeBreakoutCore()  # Fallback
        
        # Production modules
        self.position_manager = PositionLifecycleManager(max_positions=3)
        self.regime_detector = RegimeDetector()
        self.safety_checker = ExecutionSafetyChecker()
        self.quality_scorer = QualityScorer(min_score=40)  # Lowered from 55 for more trades
        self.risk_guards = RiskGuards(initial_balance=self.executor.calculate_total_equity())
        
        # Link position manager to executor for equity calculations
        self.executor.set_position_manager(self.position_manager)
        
        # ML Regime Classifier
        self.ml_regime = MLRegimeClassifier()
        self.ml_regime.load_model('models/regime_classifier.pkl')
        
        # ML Signal Confidence Scorer
        self.signal_scorer = SignalConfidenceScorer()
        self.signal_scorer.load_model('models/signal_scorer.pkl')
        
        # Multi-TF WebSocket (1m, 3m, 5m)
        self.ws = MultiTimeframeWebSocket(
            symbols=symbols,
            intervals=self.intervals,
            on_kline=self.on_new_kline,
        )
        
        # State
        self.running = False
        self.paused = False  # Pause new trades, keep monitoring
        self.trade_ids = {}
        
        # === EXECUTION SAFETY ENHANCEMENTS ===
        # Cooldown tracking: symbol -> last_exit_bar_index
        self.trade_cooldowns = {}
        self.COOLDOWN_BARS = 5  # Wait 5 bars after exit (reduced from 10)
        
        # Correlation manager
        self.correlation_manager = CorrelationManager(
            CorrelationConfig(
                max_correlated_positions=2,
                correlation_threshold=0.7,
                lookback_hours=24
            )
        )
        
        # Daily trade limit (increased for scalping)
        self.MAX_DAILY_TRADES = 20  # Increased from 10
        self.daily_trade_count = 0
        self.last_trade_date = datetime.utcnow().date()
        
        # Bar counter for cooldown tracking
        self.bar_counters = {sym: 0 for sym in symbols}
        
        # Telegram command handler for remote control
        from live_trading.monitoring.telegram_commands import TelegramCommandHandler
        self.telegram_commands = TelegramCommandHandler(
            bot_controller=self,
            telegram_token=telegram_token,
            authorized_chat_id=telegram_chat_id
        )
        
        # Sync risk guards with actual balance (prevents phantom drawdown on restart)
        self.risk_guards.sync_with_balance(self.executor.calculate_total_equity())
        
        # === PHASE 5: ONLINE LEARNING & DATA VALIDATION ===
        # Online learner for continuous improvement
        self.online_learner = OnlineLearner(model_path='models/online_learner.pkl')
        
        # Data validator for freshness checks
        self.data_validator = DataValidator(max_stale_minutes=5)
        
        # Market microstructure analyzer (S/R, Order Flow)
        self.microstructure = MarketMicrostructure()
        
        # === PHASE 9: COMPLETE MODULE INTEGRATION ===
        # Production model monitoring with drift detection
        self.model_monitor = ProductionModelMonitor(
            telegram_alert=self.telegram,
            alert_threshold=0.15,
            check_interval=50
        )
        # Register models for monitoring
        self.model_monitor.register_model('regime_classifier', baseline_accuracy=0.6775)
        self.model_monitor.register_model('signal_scorer', baseline_accuracy=0.833)
        
        # Enhanced feature pipeline
        self.feature_pipeline = FeaturePipeline()
        
        # Ensemble signal scorer
        self.ensemble_scorer = EnsembleSignalScorer()
        self.ensemble_scorer.load_models()
        
        # Model retrainer for scheduled retraining
        self.model_retrainer = ModelRetrainer()
        
        # Monte Carlo simulator for risk analysis
        self.monte_carlo = MonteCarloSimulator
        
        # Trade analytics for reporting
        self.trade_analytics = TradeAnalytics
        
        # No-trade analyzer for missed opportunities
        self.no_trade_analyzer = NoTradeAnalyzer()
        
        logger.info(f"🚀 Multi-TF Bot initialized: {symbols} × {self.intervals}")
        logger.info(f"📊 Online Learning: {self.online_learner.get_stats()}")
        logger.info(f"🔬 Phase 9 modules loaded: ModelMonitor, EnsembleScorer, MonteCarlo")
        
    async def on_new_kline(self, kline: dict):
        """Handle new kline from MultiTF WebSocket."""
        symbol = kline.get('symbol', '?')
        interval = kline.get('interval', '?')
        is_closed = kline.get('is_closed', False)
        
        # Skip non-closed candles
        if not is_closed:
            return
        
        logger.info(f"🔔 CANDLE CLOSED: {symbol} {interval} | ${kline.get('close', 0):,.2f}")
        
        # Increment bar counter for cooldown tracking
        if symbol in self.bar_counters:
            self.bar_counters[symbol] += 1
        
        # Update equity for risk tracking (includes unrealized PnL)
        total_equity = self.executor.calculate_total_equity()
        self.risk_guards.update_equity(total_equity)
        
        # Get all TF data from manager
        dfs = self.ws.manager.get_all_intervals(symbol)
        
        if not dfs:
            logger.info(f"⏳ Waiting for data: {symbol}")
            return
        
        # Log data availability
        data_info = {tf: len(df) for tf, df in dfs.items()}
        logger.info(f"📈 Data: {data_info}")
        
        # Use 5m for position updates (most reliable)
        if '5m' in dfs and len(dfs['5m']) >= 50:
            await self._update_positions(dfs['5m'])
        
        # Generate signals using multi-TF consensus
        await self._check_entry_signal_multi_tf(symbol, dfs, total_equity)
    
    async def _check_entry_signal(self, symbol: str, df: pd.DataFrame, balance: float):
        """Check for entry signal with all filters applied."""
        try:
            # 0. PAUSE CHECK - Skip if paused
            if self.paused:
                logger.info("⏸️ Bot paused - skipping entry signals")
                return
            
            # 1. RISK CHECK
            risk_result = self.risk_guards.check_can_trade(
                capital=balance,
                current_atr=self._get_atr(df),
                normal_atr=self.regime_detector.normal_atr or self._get_atr(df),
            )
            
            if risk_result.action == RiskAction.KILL_SWITCH:
                logger.error(f"🚨 KILL SWITCH: {risk_result.reason}")
                # self.telegram.kill_switch_alert("Risk Guard", risk_result.reason)  # Disabled per user request
                self.running = False
                return
            
            if risk_result.action == RiskAction.BLOCK:
                logger.warning(f"⚠️ Trade blocked: {risk_result.reason}")
                return
            
            size_multiplier = risk_result.size_multiplier
            
            # 1.5 VOLATILITY FILTER - Only trade when there's sufficient movement
            current_price = df['close'].iloc[-1]
            current_atr = self._get_atr(df)
            volatility_pct = (current_atr / current_price) * 100
            
            MIN_VOLATILITY_PCT = 0.3  # Minimum 0.3% ATR required
            if volatility_pct < MIN_VOLATILITY_PCT:
                logger.info(f"📉 Low volatility filter: ATR={volatility_pct:.3f}% (need >= {MIN_VOLATILITY_PCT}%)")
                return
            
            # 2. REGIME CHECK
            regime_analysis = self.regime_detector.analyze(df)
            
            if not regime_analysis.can_trade:
                logger.info(f"📊 Regime blocks trade: {regime_analysis.block_reason}")
                return
            
            size_multiplier *= regime_analysis.size_multiplier
            
            # 2.5 ML REGIME CHECK (With Fallback)
            ml_prediction = self.ml_regime.predict(df)
            if ml_prediction:
                # Stricter: block ranging markets with high confidence
                if ml_prediction.prediction == "RANGE" and ml_prediction.confidence > 0.70:
                    logger.info(f"🤖 ML blocks: RANGE ({ml_prediction.confidence:.0%})")
                    return
                
                # Stricter: block uncertain markets
                if ml_prediction.prediction == "UNCERTAIN" and ml_prediction.confidence > 0.80:
                    logger.info(f"🤖 ML blocks: UNCERTAIN ({ml_prediction.confidence:.0%})")
                    return
                
                # Boost size for high confidence TREND (increased multiplier)
                if ml_prediction.prediction == "TREND" and ml_prediction.confidence > 0.75:
                    size_multiplier *= 1.25  # Increased from 1.1
                    logger.info(f"🤖 ML boost: TREND ({ml_prediction.confidence:.0%})")
            else:
                # ML FALLBACK: Model failed or not loaded - continue without ML check
                logger.debug("🤖 ML regime unavailable - using rule-based only")
            
            # 3. CHECK POSITION CAPACITY
            if len(self.position_manager.positions) >= 3:
                return
            
            if symbol in self.position_manager.positions:
                return
            
            # 4. GENERATE SIGNAL
            setup = self.strategy.generate_signal(df, balance)
            
            if not setup:
                return
            
            # 5. EXECUTION SAFETY
            direction = "long" if setup.signal == TradeSignal.LONG else "short"
            safety_result = self.safety_checker.check_entry_safety(
                df=df,
                side=direction,
                entry_price=setup.entry_price,
            )
            
            if not safety_result.is_safe:
                logger.warning(f"⚠️ Execution unsafe: {safety_result.block_reason}")
                return
            
            # 6. QUALITY SCORE
            atr = self._get_atr(df)
            volume_ratio = self._get_volume_ratio(df)
            squeeze_bars = getattr(setup, 'squeeze_bars', 5)
            
            quality = self.quality_scorer.calculate_score(
                squeeze_bars=squeeze_bars,
                volume_ratio=volume_ratio,
                adx=regime_analysis.adx,
                htf_aligned=True,  # Assume aligned for now
                entry_hour_utc=datetime.utcnow().hour,
            )
            
            if not quality.is_tradeable:
                logger.info(f"📊 Quality too low: {quality.total_score}/100")
                return
            
            # 6.5 ML SIGNAL CONFIDENCE (Relaxed thresholds + Fallback)
            signal_features = SignalConfidenceScorer.extract_features(df, squeeze_bars)
            signal_pred = self.signal_scorer.predict(signal_features)
            
            if signal_pred:
                # Relaxed: allow signals with expected R >= 0.3 (was 0.5)
                if signal_pred.expected_r < 0.3:
                    logger.info(f"🤖 Signal scorer blocks: Expected R={signal_pred.expected_r:.2f} (need >= 0.3)")
                    return
                
                # Boost multipliers for strong signals
                if signal_pred.expected_r > 1.0:
                    size_multiplier *= 1.3
                    logger.info(f"🤖 Signal boost: Expected R={signal_pred.expected_r:.2f}")
                elif signal_pred.expected_r > 0.7:
                    size_multiplier *= 1.15
                    logger.info(f"🤖 Signal boost (moderate): Expected R={signal_pred.expected_r:.2f}")
            else:
                # ML FALLBACK: Use quality score if ML fails
                if quality.total_score < 50:
                    logger.info(f"📊 ML fallback: Quality {quality.total_score} < 50, skipping")
                    return
                logger.info(f"📊 ML fallback: Using quality score {quality.total_score} (ML unavailable)")
            
            # 7. EXECUTE TRADE
            adjusted_quantity = setup.position_size * size_multiplier
            
            side = OrderSide.BUY if setup.signal == TradeSignal.LONG else OrderSide.SELL
            
            result = self.executor.place_market_order(
                symbol=symbol.replace("USDT", "/USDT"),
                side=side,
                quantity=adjusted_quantity,
            )
            
            if not result.success:
                logger.error(f"❌ Order failed: {result.error}")
                self.risk_guards.record_api_error(result.error)
                self.telegram.error_alert("Order Execution", result.error)
                return
            
            self.risk_guards.reset_api_errors()
            
            # 8. OPEN MANAGED POSITION
            pos_side = "long" if setup.signal == TradeSignal.LONG else "short"
            
            position = self.position_manager.open_position(
                symbol=symbol,
                side=pos_side,
                entry_price=result.filled_price,
                quantity=result.filled_quantity,
                stop_loss=setup.stop_loss,
                take_profit=setup.take_profit,
                atr=atr,
            )
            
            if position:
                # Log to database
                trade_id = self.trade_logger.log_entry(
                    symbol=symbol,
                    side=pos_side,
                    entry_price=result.filled_price,
                    quantity=result.filled_quantity,
                    stop_loss=setup.stop_loss,
                    take_profit=setup.take_profit,
                )
                self.trade_ids[symbol] = trade_id
                
                # Send alert
                self.telegram.trade_entry_alert(
                    symbol=symbol,
                    side=pos_side,
                    entry_price=result.filled_price,
                    quantity=result.filled_quantity,
                    stop_loss=setup.stop_loss,
                    take_profit=setup.take_profit,
                )
                
                logger.info(
                    f"✅ TRADE OPENED: {pos_side.upper()} {symbol} @ ${result.filled_price:,.2f} | "
                    f"Quality: {quality.total_score} | Regime: {regime_analysis.regime.value}"
                )
            
        except Exception as e:
            logger.error(f"❌ Entry signal error: {e}")
            self.telegram.error_alert("Entry Signal", str(e))
    
    async def _check_entry_signal_multi_tf(
        self, symbol: str, dfs: dict, balance: float
    ):
        """Check for entry signal using multi-TF consensus."""
        try:
            # Need at least one TF with data
            if not dfs:
                return
            
            # Use 5m for regime/risk checks (most stable)
            # Fix: Check for None explicitly to avoid DataFrame boolean ambiguity
            primary_df = None
            for tf in ['5m', '3m', '1m']:
                if tf in dfs and dfs[tf] is not None and len(dfs[tf]) > 0:
                    primary_df = dfs[tf]
                    break
            
            if primary_df is None or len(primary_df) < 30:
                return
            
            # 1. RISK CHECK
            risk_result = self.risk_guards.check_can_trade(
                capital=balance,
                current_atr=self._get_atr(primary_df),
                normal_atr=self.regime_detector.normal_atr or self._get_atr(primary_df),
            )
            
            if risk_result.action == RiskAction.KILL_SWITCH:
                logger.error(f"🚨 KILL SWITCH: {risk_result.reason}")
                # self.telegram.kill_switch_alert("Risk Guard", risk_result.reason)  # Disabled per user request
                self.running = False
                return
            
            if risk_result.action == RiskAction.BLOCK:
                return
            
            size_multiplier = risk_result.size_multiplier
            
            # 2. REGIME CHECK
            regime_analysis = self.regime_detector.analyze(primary_df)
            regime = regime_analysis.regime.value if regime_analysis.regime else "UNCERTAIN"
            
            # 3. ML REGIME (relaxed)
            ml_pred = self.ml_regime.predict(primary_df)
            if ml_pred:
                if ml_pred.prediction == "RANGE" and ml_pred.confidence > 0.55:
                    logger.debug(f"🤖 ML says RANGE ({ml_pred.confidence:.0%})")
                    regime = "RANGE"
            
            # 4. CHECK POSITION CAPACITY
            if len(self.position_manager.positions) >= 3:
                return
            if symbol in self.position_manager.positions:
                return
            
            # === EXECUTION SAFETY FILTERS ===
            
            # 4.1 COOLDOWN CHECK - Wait N bars after last exit
            current_bar = self.bar_counters.get(symbol, 0)
            if symbol in self.trade_cooldowns:
                last_exit_bar = self.trade_cooldowns[symbol]
                bars_since_exit = current_bar - last_exit_bar
                if bars_since_exit < self.COOLDOWN_BARS:
                    logger.info(f"⏳ Cooldown active: {symbol} ({bars_since_exit}/{self.COOLDOWN_BARS} bars)")
                    return
            
            # 4.2 MARKET HOURS FILTER - Avoid low liquidity periods
            current_hour = datetime.utcnow().hour
            if current_hour in self.LOW_LIQUIDITY_HOURS:
                logger.info(f"🌙 Low liquidity hours: {current_hour}:00 UTC - skipping")
                return
            
            # 4.3 DAILY TRADE LIMIT
            today = datetime.utcnow().date()
            if today != self.last_trade_date:
                self.daily_trade_count = 0
                self.last_trade_date = today
            
            if self.daily_trade_count >= self.MAX_DAILY_TRADES:
                logger.info(f"📊 Daily trade limit reached: {self.daily_trade_count}/{self.MAX_DAILY_TRADES}")
                return
            
            # 4.4 CORRELATION FILTER
            open_positions = list(self.position_manager.positions.keys())
            if open_positions:
                # Update correlation manager with current prices
                for sym in self.symbols:
                    try:
                        price = self.executor.get_current_price(sym.replace("USDT", "/USDT"))
                        if price:
                            self.correlation_manager.update_prices(sym, price)
                    except:
                        pass
                
                # Check correlation limit
                corr_result = self.correlation_manager.check_correlation_limit(symbol, open_positions)
                if not corr_result.can_open_position:
                    logger.info(f"🔗 Correlation filter: {corr_result.reason}")
                    return
                
                # Adjust size for correlation
                size_multiplier *= corr_result.size_multiplier
            
            # 5. MULTI-TF SIGNAL GENERATION
            logger.info(f"🔍 Checking signals for {symbol} | Regime: {regime}")
            
            signals = self.strategy_selector.generate_signals_all(
                dfs=dfs,
                balance=balance,
                regime=regime,
                symbol=symbol,
            )
            
            logger.info(f"🎯 Signals generated: {len(signals) if signals else 0}")
            
            if not signals:
                logger.info(f"❌ No signals for {symbol}")
                return
            
            # 6. CONSENSUS CHECK (min 2 TFs agree)
            setup = self.strategy_selector.consensus_signal(signals, min_agreement=2)
            
            # If no consensus, use best single signal from 5m or 3m
            if not setup:
                for interval in ['5m', '3m', '1m']:
                    for sig_interval, sig_setup in signals:
                        if sig_interval == interval:
                            setup = sig_setup
                            setup.metadata['single_tf'] = True
                            logger.info(f"📊 Using single-TF signal: {interval}")
                            break
                    if setup:
                        break
            
            if not setup:
                return
            
            # 7. SAFETY CHECK
            direction = "long" if setup.signal == TradeSignal.LONG else "short"
            safety_result = self.safety_checker.check_entry_safety(
                df=primary_df,
                side=direction,
                entry_price=setup.entry_price,
            )
            
            if not safety_result.is_safe:
                logger.warning(f"⚠️ Execution unsafe: {safety_result.block_reason}")
                return
            
            # 8. QUALITY SCORE (using metadata confidence)
            if setup.confidence < 0.4:
                logger.info(f"📊 Low confidence: {setup.confidence:.0%}")
                return
            
            # Boost for high confidence or consensus
            if setup.metadata.get('consensus_count', 1) >= 2:
                size_multiplier *= 1.2
                logger.info(f"🎯 Consensus boost: {setup.metadata['consensus_count']} TFs")
            
            if setup.confidence > 0.75:
                size_multiplier *= 1.15
            
            # 9. EXECUTE TRADE
            adjusted_quantity = setup.position_size * size_multiplier
            side = OrderSide.BUY if setup.signal == TradeSignal.LONG else OrderSide.SELL
            
            result = self.executor.place_market_order(
                symbol=symbol.replace("USDT", "/USDT"),
                side=side,
                quantity=adjusted_quantity,
            )
            
            if not result.success:
                logger.error(f"❌ Order failed: {result.error}")
                self.risk_guards.record_api_error(result.error)
                return
            
            self.risk_guards.reset_api_errors()
            
            # 10. OPEN MANAGED POSITION
            pos_side = "long" if setup.signal == TradeSignal.LONG else "short"
            atr = self._get_atr(primary_df) if '5m' in dfs else 100.0
            
            self.position_manager.open_position(
                symbol=symbol,
                side=pos_side,
                entry_price=result.filled_price,
                quantity=result.filled_quantity,
                stop_loss=setup.stop_loss,
                take_profit=setup.take_profit,
                atr=atr,
            )
            
            # Log trade
            trade_id = self.trade_logger.log_entry(
                symbol=symbol,
                side=pos_side,
                entry_price=result.filled_price,
                quantity=result.filled_quantity,
                stop_loss=setup.stop_loss,
                take_profit=setup.take_profit,
            )
            self.trade_ids[symbol] = trade_id
            
            # Telegram alert
            strategy_name = setup.metadata.get('strategy', 'multi_tf')
            intervals = setup.metadata.get('consensus_intervals', [setup.metadata.get('interval', '?')])
            
            self.telegram.trade_entry_alert(
                symbol=symbol,
                side=pos_side,
                entry_price=result.filled_price,
                quantity=result.filled_quantity,
                stop_loss=setup.stop_loss,
                take_profit=setup.take_profit,
            )
            
            logger.info(
                f"✅ MULTI-TF TRADE: {pos_side.upper()} {symbol} @ ${result.filled_price:,.2f} | "
                f"Strategy: {strategy_name} | TFs: {intervals} | Conf: {setup.confidence:.0%}"
            )
            
        except Exception as e:
            logger.error(f"❌ Multi-TF entry error: {e}")
            import traceback
            traceback.print_exc()
    
    async def _update_positions(self, df: pd.DataFrame):
        """Update all positions with lifecycle management."""
        try:
            # Get current prices
            prices = {}
            for symbol in self.symbols:
                price = self.executor.get_current_price(symbol.replace("USDT", "/USDT"))
                if price:
                    prices[symbol] = price
            
            # Update positions and get actions
            actions = self.position_manager.update_all(prices)
            
            for action in actions:
                symbol = action['symbol']
                
                if action['action'] == 'close':
                    await self._execute_close(symbol, action)
                
                elif action['action'] == 'partial_close':
                    await self._execute_partial_close(symbol, action)
                    
        except Exception as e:
            logger.error(f"❌ Position update error: {e}")
    
    async def _execute_close(self, symbol: str, action: dict):
        """Execute position close."""
        position = self.position_manager.positions.get(symbol)
        if not position:
            return
        
        side = OrderSide.SELL if position.side == "long" else OrderSide.BUY
        
        result = self.executor.place_market_order(
            symbol=symbol.replace("USDT", "/USDT"),
            side=side,
            quantity=action['quantity'],
        )
        
        if result.success:
            pnl = position.get_unrealized_pnl(result.filled_price)
            pnl_pct = (result.filled_price / position.entry_price - 1) * 100
            if position.side == "short":
                pnl_pct = -pnl_pct
            
            # Record for risk tracking
            balance = self.executor.get_balance("USDT")
            self.risk_guards.record_trade_result(pnl, balance)
            
            # Log to database
            if symbol in self.trade_ids:
                self.trade_logger.log_exit(
                    trade_id=self.trade_ids[symbol],
                    exit_price=result.filled_price,
                    pnl=pnl,
                    pnl_pct=pnl_pct,
                    reason=action['reason'],
                )
                del self.trade_ids[symbol]
            
            # Send alert
            self.telegram.trade_exit_alert(
                symbol=symbol,
                side=position.side,
                entry_price=position.entry_price,
                exit_price=result.filled_price,
                pnl=pnl,
                pnl_pct=pnl_pct,
                reason=action['reason'],
            )
            
            logger.info(
                f"✅ TRADE CLOSED: {symbol} @ ${result.filled_price:,.2f} | "
                f"PnL: ${pnl:+,.2f} ({pnl_pct:+.1f}%) | Reason: {action['reason']}"
            )
            
            # Record cooldown for re-entry prevention
            self.trade_cooldowns[symbol] = self.bar_counters.get(symbol, 0)
            self.daily_trade_count += 1
            logger.info(f"⏳ Cooldown set for {symbol}: next entry after {self.COOLDOWN_BARS} bars")
            
            # === PHASE 5: ONLINE LEARNING UPDATE ===
            try:
                # Get current market data for trade features
                dfs = self.ws.manager.get_all_intervals(symbol)
                if dfs and '5m' in dfs:
                    df = dfs['5m']
                    normal_atr = df['close'].pct_change().rolling(20).std().mean() * df['close'].mean()
                    current_atr = self._get_atr(df)
                    
                    trade_features = TradeFeatures(
                        price_change_1m=df['close'].pct_change(1).iloc[-1] if len(df) > 1 else 0,
                        price_change_5m=df['close'].pct_change(5).iloc[-1] if len(df) > 5 else 0,
                        price_change_15m=df['close'].pct_change(15).iloc[-1] if len(df) > 15 else 0,
                        volatility_ratio=current_atr / normal_atr if normal_atr > 0 else 1.0,
                        volume_ratio=df['volume'].iloc[-1] / df['volume'].mean() if df['volume'].mean() > 0 else 1.0,
                        signal_confidence=position.entry_score / 100 if hasattr(position, 'entry_score') else 0.5,
                        regime=self.regime_detector.current_regime.regime.value if hasattr(self.regime_detector, 'current_regime') else 'unknown',
                        strategy=position.strategy if hasattr(position, 'strategy') else 'unknown',
                        hour=datetime.utcnow().hour,
                        day_of_week=datetime.utcnow().weekday(),
                        pnl=pnl,
                        is_win=pnl > 0
                    )
                    
                    self.online_learner.update(trade_features, outcome=pnl > 0)
                    logger.info(f"📊 Online Learning updated: accuracy={self.online_learner.get_accuracy():.2%}")
            except Exception as e:
                logger.warning(f"⚠️ Online learning update failed: {e}")
            
            # === PHASE 7: STRATEGY PERFORMANCE TRACKING ===
            try:
                strategy_name = position.strategy if hasattr(position, 'strategy') else 'unknown'
                r_multiple = pnl / (position.stop_loss * position.quantity) if hasattr(position, 'stop_loss') and position.stop_loss > 0 else pnl / 100
                
                tracker = get_strategy_tracker()
                tracker.record_trade(
                    strategy_name=strategy_name,
                    pnl=pnl,
                    r_multiple=r_multiple,
                    entry_time=position.entry_time if hasattr(position, 'entry_time') else datetime.utcnow(),
                    exit_time=datetime.utcnow(),
                    side=position.side,
                    symbol=symbol,
                )
                
                # Log current strategy weights
                summary = tracker.get_summary()
                logger.info(f"📊 Strategy weights: {summary['weights']}")
            except Exception as e:
                logger.warning(f"⚠️ Strategy tracking failed: {e}")
    
    async def _execute_partial_close(self, symbol: str, action: dict):
        """Execute partial position close."""
        position = self.position_manager.positions.get(symbol)
        if not position:
            return
        
        side = OrderSide.SELL if position.side == "long" else OrderSide.BUY
        
        result = self.executor.place_market_order(
            symbol=symbol.replace("USDT", "/USDT"),
            side=side,
            quantity=action['quantity'],
        )
        
        if result.success:
            pnl = (result.filled_price - position.entry_price) * action['quantity']
            if position.side == "short":
                pnl = -pnl
            
            logger.info(f"💰 PARTIAL TP: {symbol} closed {action['quantity']:.4f} @ ${result.filled_price:,.2f}")
            self.telegram.send_message(
                f"💰 PARTIAL TP: {symbol}\n"
                f"Closed: {action['quantity']:.4f}\n"
                f"Remaining: {action.get('remaining', 0):.4f}\n"
                f"PnL: ${pnl:+,.2f}"
            )
    
    def _get_atr(self, df: pd.DataFrame, period: int = 14) -> float:
        """Calculate ATR."""
        high = df['high']
        low = df['low']
        close = df['close']
        
        tr = pd.concat([
            high - low,
            abs(high - close.shift(1)),
            abs(low - close.shift(1))
        ], axis=1).max(axis=1)
        
        return tr.rolling(period).mean().iloc[-1]
    
    def _get_volume_ratio(self, df: pd.DataFrame, period: int = 20) -> float:
        """Get volume ratio vs average."""
        if 'volume' not in df.columns:
            return 1.0
        
        current = df['volume'].iloc[-1]
        avg = df['volume'].rolling(period).mean().iloc[-1]
        
        return current / avg if avg > 0 else 1.0
    
    async def _load_historical_data(self):
        """Load historical klines via REST API to fill buffers."""
        import ccxt
        
        logger.info("📥 Loading historical data...")
        
        exchange = ccxt.binance({
            'enableRateLimit': True,
        })
        
        for symbol in self.symbols:
            for interval in self.intervals:
                try:
                    # Fetch 1000 candles via REST API (max allowed by Binance)
                    ohlcv = exchange.fetch_ohlcv(
                        symbol.replace("USDT", "/USDT"),
                        timeframe=interval,
                        limit=1000
                    )
                    
                    for candle in ohlcv:
                        kline = {
                            'symbol': symbol,
                            'interval': interval,
                            'timestamp': candle[0],
                            'open': candle[1],
                            'high': candle[2],
                            'low': candle[3],
                            'close': candle[4],
                            'volume': candle[5],
                            'is_closed': True,
                        }
                        self.ws.manager.add_kline(symbol, interval, kline)
                    
                    logger.info(f"   ✅ {symbol} {interval}: {len(ohlcv)} candles")
                    
                except Exception as e:
                    logger.error(f"   ❌ {symbol} {interval}: {e}")
        
        logger.info("📥 Historical data loaded!")
    
    async def start(self):
        """Start the bot."""
        logger.info("=" * 60)
        logger.info("🤖 PRODUCTION TRADING BOT STARTING")
        logger.info("=" * 60)
        logger.info(f"Mode: {'TESTNET' if self.testnet else '🔴 LIVE'}")
        logger.info(f"Symbols: {self.symbols}")
        logger.info(f"Modules: Lifecycle, Regime, Safety, Quality, Risk")
        logger.info("=" * 60)
        
        self.running = True
        self.telegram.system_start_alert()
        
        # Start Telegram command listener for remote control
        self.telegram_commands.start_listening()
        logger.info("📱 Telegram command listener started")
        
        # Load historical data first
        await self._load_historical_data()
        
        try:
            await self.ws.start()
        except KeyboardInterrupt:
            logger.info("\n🛑 Stopping bot...")
            self.stop()
        except Exception as e:
            logger.error(f"❌ Fatal error: {e}")
            self.telegram.error_alert("System Error", str(e))
            self.stop()
    
    def stop(self):
        """Stop the bot."""
        self.running = False
        self.ws.stop()
        
        # Send daily summary
        stats = self.trade_logger.get_today_stats()
        if stats['trades'] > 0:
            self.telegram.daily_summary(
                trades_count=stats['trades'],
                wins=stats['wins'],
                losses=stats['losses'],
                daily_pnl=stats['total_pnl'],
                total_pnl=self.risk_guards.state.daily_pnl,
            )
        
        self.telegram.system_stop_alert()
        logger.info("✅ Bot stopped")
    
    # ==================== REMOTE CONTROL METHODS ====================
    
    def start_trading(self):
        """Start the bot (called by Telegram /start command)."""
        if not self.running:
            self.running = True
            self.paused = False
            logger.info("🟢 Bot started via Telegram command")
    
    def stop_trading(self):
        """Stop the bot gracefully (called by Telegram /stop command)."""
        if self.running:
            self.running = False
            logger.info("🛑 Bot stopped via Telegram command")
    
    def pause_trading(self):
        """Pause new trades, keep monitoring (called by Telegram /pause command)."""
        if not self.paused:
            self.paused = True
            logger.info("⏸️ Trading paused via Telegram command")
    
    def resume_trading(self):
        """Resume taking trades (called by Telegram /resume command)."""
        if self.paused:
            self.paused = False
            logger.info("▶️ Trading resumed via Telegram command")


async def main():
    """Main entry point."""
    from dotenv import load_dotenv
    import os
    
    load_dotenv()
    
    CONFIG = {
        'api_key': os.getenv('BINANCE_API_KEY'),
        'api_secret': os.getenv('BINANCE_API_SECRET'),
        'telegram_token': os.getenv('TELEGRAM_BOT_TOKEN'),
        'telegram_chat_id': os.getenv('TELEGRAM_CHAT_ID'),
        'symbols': ['BTCUSDT', 'ETHUSDT'],
        'testnet': os.getenv('TESTNET', 'True').lower() == 'true',
        'demo_trading': os.getenv('DEMO_TRADING', 'True').lower() == 'true',  # Binance demo mode
    }
    
    required = ['api_key', 'api_secret', 'telegram_token', 'telegram_chat_id']
    missing = [k for k in required if not CONFIG[k]]
    
    if missing:
        print(f"❌ Missing config: {', '.join(missing)}")
        return
    
    bot = ProductionTradingBot(**CONFIG)
    await bot.start()


if __name__ == "__main__":
    asyncio.run(main())
