"""
Session-Based Edge Analysis

Trading edge from market session timing.
Exploits liquidity concentration during specific hours.
"""

import numpy as np
import pandas as pd
from typing import Optional, Tuple, List
from dataclasses import dataclass
from datetime import datetime, time
from enum import Enum


class TradingSession(Enum):
    """Major trading sessions."""
    ASIAN = "asian"
    LONDON = "london"
    NEW_YORK = "new_york"
    LONDON_NY_OVERLAP = "london_ny_overlap"
    OFF_HOURS = "off_hours"


class SessionType(Enum):
    """Session quality for trading."""
    KILLZONE = "killzone"  # High probability
    ACTIVE = "active"      # Good liquidity
    QUIET = "quiet"        # Low activity
    AVOID = "avoid"        # Poor conditions


@dataclass
class SessionSignal:
    """Session analysis result."""
    current_session: TradingSession
    session_type: SessionType
    hours_until_killzone: float
    volatility_expected: float  # Relative to daily average
    direction_bias: int  # Based on session tendency
    trade_quality: float  # 0-1 score


class SessionEdgeAnalyzer:
    """
    Session-Based Trading Edge.
    
    Exploits the fact that institutional order flow
    concentrates in specific time windows.
    
    Key Sessions (UTC):
    - Asian: 00:00-08:00
    - London: 08:00-16:00
    - New York: 13:00-21:00
    - London/NY Overlap: 13:00-16:00 (KILLZONE)
    
    Statistical Edge:
    - 70% of daily volume in overlap sessions
    - Trends establish during London open
    - Continuations during NY open
    - 3-5% edge when trading killzones
    
    Market Microstructure Basis:
    - Liquidity clustering theory
    - Institutional execution patterns
    """
    
    # Session times in UTC
    SESSIONS = {
        TradingSession.ASIAN: (time(0, 0), time(8, 0)),
        TradingSession.LONDON: (time(8, 0), time(16, 0)),
        TradingSession.NEW_YORK: (time(13, 0), time(21, 0)),
        TradingSession.LONDON_NY_OVERLAP: (time(13, 0), time(16, 0)),
    }
    
    # Killzone windows (highest probability)
    KILLZONES = [
        (time(8, 0), time(10, 0)),   # London open
        (time(13, 0), time(15, 0)),  # NY open / overlap
        (time(19, 0), time(20, 0)),  # NY afternoon momentum
    ]
    
    def __init__(self):
        self.session_stats = {}
    
    def get_current_session(self, timestamp: datetime) -> TradingSession:
        """Determine current trading session."""
        current_time = timestamp.time()
        
        # Check overlap first (most specific)
        if self._in_range(current_time, *self.SESSIONS[TradingSession.LONDON_NY_OVERLAP]):
            return TradingSession.LONDON_NY_OVERLAP
        elif self._in_range(current_time, *self.SESSIONS[TradingSession.LONDON]):
            return TradingSession.LONDON
        elif self._in_range(current_time, *self.SESSIONS[TradingSession.NEW_YORK]):
            return TradingSession.NEW_YORK
        elif self._in_range(current_time, *self.SESSIONS[TradingSession.ASIAN]):
            return TradingSession.ASIAN
        else:
            return TradingSession.ASIAN  # Wrap around
    
    def _in_range(self, t: time, start: time, end: time) -> bool:
        """Check if time is in range."""
        if start <= end:
            return start <= t < end
        else:  # Wraps around midnight
            return t >= start or t < end
    
    def is_killzone(self, timestamp: datetime) -> bool:
        """Check if current time is in a killzone."""
        current_time = timestamp.time()
        
        for start, end in self.KILLZONES:
            if self._in_range(current_time, start, end):
                return True
        return False
    
    def hours_until_next_killzone(self, timestamp: datetime) -> float:
        """Calculate hours until next killzone."""
        current = timestamp.time()
        current_minutes = current.hour * 60 + current.minute
        
        min_hours = 24.0
        
        for start, end in self.KILLZONES:
            start_minutes = start.hour * 60 + start.minute
            
            if start_minutes > current_minutes:
                hours = (start_minutes - current_minutes) / 60
            else:
                hours = (24 * 60 - current_minutes + start_minutes) / 60
            
            min_hours = min(min_hours, hours)
        
        return min_hours
    
    def get_session_type(self, timestamp: datetime) -> SessionType:
        """Determine session quality for trading."""
        if self.is_killzone(timestamp):
            return SessionType.KILLZONE
        
        session = self.get_current_session(timestamp)
        
        if session == TradingSession.LONDON_NY_OVERLAP:
            return SessionType.KILLZONE
        elif session in [TradingSession.LONDON, TradingSession.NEW_YORK]:
            return SessionType.ACTIVE
        elif session == TradingSession.ASIAN:
            # Asian can be good for ranging strategies
            return SessionType.QUIET
        else:
            return SessionType.AVOID
    
    def analyze_session_performance(self, df: pd.DataFrame) -> dict:
        """
        Analyze historical performance by session.
        
        Useful for optimizing strategy per session.
        """
        if 'timestamp' not in df.columns and not isinstance(df.index, pd.DatetimeIndex):
            return {}
        
        timestamps = df.index if isinstance(df.index, pd.DatetimeIndex) else pd.to_datetime(df['timestamp'])
        
        result = {}
        
        for session in TradingSession:
            mask = timestamps.map(lambda t: self.get_current_session(t) == session)
            session_data = df[mask]
            
            if len(session_data) > 10:
                returns = session_data['close'].pct_change()
                result[session.value] = {
                    'avg_return': returns.mean(),
                    'volatility': returns.std(),
                    'count': len(session_data),
                    'positive_pct': (returns > 0).mean(),
                }
        
        return result
    
    def get_expected_volatility(self, timestamp: datetime) -> float:
        """
        Get expected volatility multiplier for current session.
        
        Returns multiplier relative to daily average.
        """
        session = self.get_current_session(timestamp)
        
        # Empirical volatility multipliers
        multipliers = {
            TradingSession.ASIAN: 0.7,
            TradingSession.LONDON: 1.2,
            TradingSession.NEW_YORK: 1.3,
            TradingSession.LONDON_NY_OVERLAP: 1.5,
            TradingSession.OFF_HOURS: 0.5,
        }
        
        return multipliers.get(session, 1.0)
    
    def get_direction_bias(self, timestamp: datetime, df: Optional[pd.DataFrame] = None) -> int:
        """
        Get directional bias based on session.
        
        London open: Often establishes daily direction
        NY open: Often continues London direction
        Asian: Mean reversion
        
        Returns: 1 (bullish bias), -1 (bearish bias), 0 (neutral)
        """
        session = self.get_current_session(timestamp)
        
        if df is not None and len(df) > 0:
            # Use recent price action for bias
            recent_change = df['close'].iloc[-1] / df['close'].iloc[0] - 1
            
            if session == TradingSession.LONDON:
                # London establishes direction
                return 1 if recent_change > 0 else -1
            elif session == TradingSession.NEW_YORK:
                # NY continues London direction (usually)
                return 1 if recent_change > 0.001 else (-1 if recent_change < -0.001 else 0)
            elif session == TradingSession.ASIAN:
                # Asian mean reverts
                return -1 if recent_change > 0.003 else (1 if recent_change < -0.003 else 0)
        
        return 0  # No bias without data
    
    def get_signal(self, timestamp: datetime, df: Optional[pd.DataFrame] = None) -> SessionSignal:
        """
        Get comprehensive session signal.
        
        Returns structured signal for strategy integration.
        """
        session = self.get_current_session(timestamp)
        session_type = self.get_session_type(timestamp)
        hours_to_kz = self.hours_until_next_killzone(timestamp)
        vol_expected = self.get_expected_volatility(timestamp)
        direction = self.get_direction_bias(timestamp, df)
        
        # Trade quality score
        if session_type == SessionType.KILLZONE:
            quality = 0.9
        elif session_type == SessionType.ACTIVE:
            quality = 0.7
        elif session_type == SessionType.QUIET:
            quality = 0.4
        else:
            quality = 0.1
        
        return SessionSignal(
            current_session=session,
            session_type=session_type,
            hours_until_killzone=hours_to_kz,
            volatility_expected=vol_expected,
            direction_bias=direction,
            trade_quality=quality,
        )
    
    def should_trade(self, timestamp: datetime) -> Tuple[bool, float]:
        """
        Determine if session conditions favor trading.
        
        Returns:
            (should_trade, quality_score)
        """
        session_type = self.get_session_type(timestamp)
        
        if session_type == SessionType.KILLZONE:
            return True, 0.9
        elif session_type == SessionType.ACTIVE:
            return True, 0.7
        elif session_type == SessionType.QUIET:
            return False, 0.4  # Consider for mean reversion only
        else:
            return False, 0.1
