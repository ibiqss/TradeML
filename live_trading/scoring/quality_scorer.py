"""
Trade Quality Scoring

Rule-based setup quality assessment without ML.
Enables post-trade learning by storing trade metadata.
"""

from dataclasses import dataclass, field
from typing import Dict, Optional, List
from datetime import datetime
import logging

logger = logging.getLogger(__name__)


@dataclass
class QualityScore:
    """Trade quality score result."""
    total_score: int  # 0-100
    components: Dict[str, int]
    is_tradeable: bool
    block_reason: Optional[str] = None


@dataclass
class TradeMetadata:
    """Metadata stored for each trade."""
    # Identity
    symbol: str
    side: str
    entry_time: datetime
    
    # Quality
    quality_score: int
    
    # Market conditions
    adx_at_entry: float
    atr_at_entry: float
    volume_ratio: float
    squeeze_bars: int
    breakout_strength: float
    
    # Regime
    regime: str
    htf_aligned: bool
    
    # Session
    session: str  # "ASIA", "LONDON", "NY", "OVERLAP"
    day_of_week: int
    
    # Post-trade (filled after exit)
    exit_time: Optional[datetime] = None
    exit_price: Optional[float] = None
    pnl: Optional[float] = None
    pnl_r: Optional[float] = None
    exit_reason: Optional[str] = None


class QualityScorer:
    """
    Calculates trade setup quality score.
    
    Score Components (0-100):
    - Squeeze quality: 0-20 points
    - Volume spike: 0-15 points
    - Trend strength: 0-15 points
    - Session timing: 0-10 points
    - HTF alignment: 0-10 points
    - Base score: 30 points
    
    Minimum threshold: 60 to trade
    """
    
    def __init__(
        self,
        min_score: int = 60,
        base_score: int = 30,
    ):
        self.min_score = min_score
        self.base_score = base_score
        
        # Session definitions (UTC hours)
        self.sessions = {
            'ASIA': (0, 8),
            'LONDON': (8, 12),
            'NY': (13, 21),
            'OVERLAP': (13, 17),  # London/NY overlap
        }
    
    def calculate_score(
        self,
        squeeze_bars: int,
        volume_ratio: float,
        adx: float,
        htf_aligned: bool,
        entry_hour_utc: int = None,
    ) -> QualityScore:
        """
        Calculate setup quality score.
        
        Args:
            squeeze_bars: Number of bars in squeeze
            volume_ratio: Current volume / 20-bar avg
            adx: ADX value
            htf_aligned: Whether HTF trend matches signal
            entry_hour_utc: Hour of entry (UTC)
        """
        components = {}
        
        # Base score
        components['base'] = self.base_score
        
        # Squeeze quality (0-20)
        # More bars = better squeeze = higher score
        squeeze_score = min(squeeze_bars / 10, 1) * 20
        components['squeeze'] = int(squeeze_score)
        
        # Volume spike (0-15)
        # Higher volume = stronger breakout
        volume_score = min(volume_ratio / 3, 1) * 15
        components['volume'] = int(volume_score)
        
        # Trend strength (0-15)
        # ADX above 25 starts scoring, caps at 50
        if adx >= 25:
            trend_score = min((adx - 25) / 25, 1) * 15
        else:
            trend_score = 0
        components['trend'] = int(trend_score)
        
        # Session timing (0-10)
        if entry_hour_utc is not None:
            session_score = self._score_session(entry_hour_utc)
        else:
            session_score = 5  # Default if unknown
        components['session'] = session_score
        
        # HTF alignment (0-10)
        htf_score = 10 if htf_aligned else 0
        components['htf'] = htf_score
        
        # Total
        total = sum(components.values())
        total = min(total, 100)
        
        # Determine if tradeable
        is_tradeable = total >= self.min_score
        block_reason = None if is_tradeable else f"LOW_QUALITY_SCORE_{total}"
        
        return QualityScore(
            total_score=total,
            components=components,
            is_tradeable=is_tradeable,
            block_reason=block_reason,
        )
    
    def _score_session(self, hour_utc: int) -> int:
        """Score based on session timing."""
        # London/NY overlap is best
        if 13 <= hour_utc <= 17:
            return 10
        # NY session
        elif 13 <= hour_utc <= 21:
            return 8
        # London session
        elif 8 <= hour_utc <= 12:
            return 7
        # Asia session (less liquid for crypto, but ok)
        elif 0 <= hour_utc <= 8:
            return 5
        else:
            return 3
    
    def get_session(self, hour_utc: int) -> str:
        """Get current session name."""
        if 13 <= hour_utc <= 17:
            return "OVERLAP"
        elif 13 <= hour_utc <= 21:
            return "NY"
        elif 8 <= hour_utc <= 12:
            return "LONDON"
        else:
            return "ASIA"
    
    def create_metadata(
        self,
        symbol: str,
        side: str,
        quality_score: int,
        adx: float,
        atr: float,
        volume_ratio: float,
        squeeze_bars: int,
        breakout_strength: float,
        regime: str,
        htf_aligned: bool,
    ) -> TradeMetadata:
        """Create trade metadata for storage."""
        now = datetime.utcnow()
        
        return TradeMetadata(
            symbol=symbol,
            side=side,
            entry_time=now,
            quality_score=quality_score,
            adx_at_entry=adx,
            atr_at_entry=atr,
            volume_ratio=volume_ratio,
            squeeze_bars=squeeze_bars,
            breakout_strength=breakout_strength,
            regime=regime,
            htf_aligned=htf_aligned,
            session=self.get_session(now.hour),
            day_of_week=now.weekday(),
        )


class QualityStatistics:
    """
    Tracks quality score statistics over time.
    
    Used for filtering low-quality setups in the future
    without real-time parameter changes.
    """
    
    def __init__(self):
        self.trades: List[TradeMetadata] = []
    
    def add_trade(self, metadata: TradeMetadata):
        """Add completed trade to statistics."""
        self.trades.append(metadata)
    
    def get_win_rate_by_score_bracket(self) -> Dict[str, float]:
        """Get win rate for each score bracket."""
        brackets = {
            '90-100': [],
            '80-89': [],
            '70-79': [],
            '60-69': [],
            'below_60': [],
        }
        
        for trade in self.trades:
            if trade.pnl is None:
                continue
            
            score = trade.quality_score
            won = trade.pnl > 0
            
            if score >= 90:
                brackets['90-100'].append(won)
            elif score >= 80:
                brackets['80-89'].append(won)
            elif score >= 70:
                brackets['70-79'].append(won)
            elif score >= 60:
                brackets['60-69'].append(won)
            else:
                brackets['below_60'].append(won)
        
        return {
            bracket: sum(wins) / len(wins) * 100 if wins else 0
            for bracket, wins in brackets.items()
        }
    
    def get_summary(self) -> Dict:
        """Get overall statistics summary."""
        completed = [t for t in self.trades if t.pnl is not None]
        
        if not completed:
            return {'total': 0}
        
        wins = [t for t in completed if t.pnl > 0]
        
        return {
            'total': len(completed),
            'wins': len(wins),
            'losses': len(completed) - len(wins),
            'win_rate': len(wins) / len(completed) * 100,
            'avg_score': sum(t.quality_score for t in completed) / len(completed),
            'win_rate_by_bracket': self.get_win_rate_by_score_bracket(),
        }
