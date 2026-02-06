"""
Trade Analytics Module

Deep analysis of trading performance by strategy, symbol, and time.
"""

import sqlite3
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Optional
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TradeAnalytics:
    """
    Comprehensive trade analytics.
    
    Features:
    - Per-strategy performance
    - Time-based analysis
    - Pattern recognition
    - Risk metrics
    """
    
    def __init__(self, db_path: str = "trades.db"):
        self.db_path = db_path
    
    def _get_connection(self):
        """Get database connection."""
        return sqlite3.connect(self.db_path)
    
    def get_all_trades(self) -> pd.DataFrame:
        """Load all trades from database."""
        conn = self._get_connection()
        df = pd.read_sql_query("SELECT * FROM trades", conn)
        conn.close()
        
        # Parse datetime columns
        if 'entry_time' in df.columns:
            df['entry_time'] = pd.to_datetime(df['entry_time'])
        if 'exit_time' in df.columns:
            df['exit_time'] = pd.to_datetime(df['exit_time'])
        
        return df
    
    def get_closed_trades(self) -> pd.DataFrame:
        """Get only closed trades."""
        df = self.get_all_trades()
        return df[df['status'] == 'closed']
    
    # ==================== STRATEGY ANALYSIS ====================
    
    def strategy_performance(self) -> pd.DataFrame:
        """
        Calculate performance metrics per strategy.
        
        Returns DataFrame with:
        - Trades count
        - Win rate
        - Total PnL
        - Average PnL
        - Profit factor
        - Best/Worst trade
        """
        conn = self._get_connection()
        
        # Note: strategy column might not exist in current schema
        # Using side as a proxy for now
        query = """
        SELECT 
            side as strategy,
            COUNT(*) as trades,
            SUM(CASE WHEN pnl > 0 THEN 1 ELSE 0 END) as wins,
            SUM(CASE WHEN pnl <= 0 THEN 1 ELSE 0 END) as losses,
            ROUND(SUM(pnl), 2) as total_pnl,
            ROUND(AVG(pnl), 2) as avg_pnl,
            ROUND(MAX(pnl), 2) as best_trade,
            ROUND(MIN(pnl), 2) as worst_trade,
            ROUND(SUM(CASE WHEN pnl > 0 THEN pnl ELSE 0 END), 2) as gross_profit,
            ROUND(ABS(SUM(CASE WHEN pnl < 0 THEN pnl ELSE 0 END)), 2) as gross_loss
        FROM trades 
        WHERE status = 'closed'
        GROUP BY side
        ORDER BY total_pnl DESC
        """
        
        df = pd.read_sql_query(query, conn)
        conn.close()
        
        # Calculate derived metrics
        if not df.empty:
            df['win_rate'] = (df['wins'] / df['trades'] * 100).round(1)
            df['profit_factor'] = (df['gross_profit'] / df['gross_loss'].replace(0, 1)).round(2)
        
        return df
    
    def symbol_performance(self) -> pd.DataFrame:
        """Calculate performance metrics per symbol."""
        conn = self._get_connection()
        
        query = """
        SELECT 
            symbol,
            COUNT(*) as trades,
            SUM(CASE WHEN pnl > 0 THEN 1 ELSE 0 END) as wins,
            ROUND(SUM(pnl), 2) as total_pnl,
            ROUND(AVG(pnl), 2) as avg_pnl,
            ROUND(MAX(pnl), 2) as best_trade,
            ROUND(MIN(pnl), 2) as worst_trade
        FROM trades 
        WHERE status = 'closed'
        GROUP BY symbol
        ORDER BY total_pnl DESC
        """
        
        df = pd.read_sql_query(query, conn)
        conn.close()
        
        if not df.empty:
            df['win_rate'] = (df['wins'] / df['trades'] * 100).round(1)
        
        return df
    
    # ==================== TIME ANALYSIS ====================
    
    def hourly_performance(self) -> pd.DataFrame:
        """Analyze performance by hour of day."""
        df = self.get_closed_trades()
        
        if df.empty or 'entry_time' not in df.columns:
            return pd.DataFrame()
        
        df['hour'] = df['entry_time'].dt.hour
        
        hourly = df.groupby('hour').agg({
            'pnl': ['count', 'sum', 'mean'],
            'id': 'count'
        }).round(2)
        
        hourly.columns = ['trade_count', 'total_pnl', 'avg_pnl', 'count']
        hourly = hourly.reset_index()
        
        # Calculate win rate
        wins_by_hour = df[df['pnl'] > 0].groupby('hour').size()
        hourly['wins'] = hourly['hour'].map(wins_by_hour).fillna(0)
        hourly['win_rate'] = (hourly['wins'] / hourly['trade_count'] * 100).round(1)
        
        return hourly
    
    def daily_performance(self) -> pd.DataFrame:
        """Analyze performance by day of week."""
        df = self.get_closed_trades()
        
        if df.empty or 'entry_time' not in df.columns:
            return pd.DataFrame()
        
        df['day_of_week'] = df['entry_time'].dt.day_name()
        
        days_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        
        daily = df.groupby('day_of_week').agg({
            'pnl': ['count', 'sum', 'mean']
        }).round(2)
        
        daily.columns = ['trades', 'total_pnl', 'avg_pnl']
        daily = daily.reset_index()
        daily['day_of_week'] = pd.Categorical(daily['day_of_week'], categories=days_order, ordered=True)
        daily = daily.sort_values('day_of_week')
        
        return daily
    
    def weekly_summary(self) -> pd.DataFrame:
        """Get weekly trading summary."""
        df = self.get_closed_trades()
        
        if df.empty or 'exit_time' not in df.columns:
            return pd.DataFrame()
        
        df['week'] = df['exit_time'].dt.isocalendar().week
        df['year'] = df['exit_time'].dt.year
        df['year_week'] = df['year'].astype(str) + '-W' + df['week'].astype(str).str.zfill(2)
        
        weekly = df.groupby('year_week').agg({
            'pnl': ['count', 'sum', 'mean'],
        }).round(2)
        
        weekly.columns = ['trades', 'total_pnl', 'avg_pnl']
        weekly = weekly.reset_index()
        weekly['cumulative_pnl'] = weekly['total_pnl'].cumsum()
        
        return weekly
    
    # ==================== RISK METRICS ====================
    
    def calculate_drawdown(self) -> Dict:
        """Calculate drawdown statistics."""
        df = self.get_closed_trades()
        
        if df.empty or 'pnl' not in df.columns:
            return {'max_drawdown': 0, 'current_drawdown': 0, 'drawdown_duration': 0}
        
        df = df.sort_values('exit_time')
        df['cumulative_pnl'] = df['pnl'].cumsum()
        df['peak'] = df['cumulative_pnl'].cummax()
        df['drawdown'] = df['peak'] - df['cumulative_pnl']
        
        max_drawdown = df['drawdown'].max()
        current_drawdown = df['drawdown'].iloc[-1] if len(df) > 0 else 0
        
        # Find longest drawdown period
        in_drawdown = df['drawdown'] > 0
        drawdown_starts = in_drawdown & ~in_drawdown.shift(1).fillna(False)
        drawdown_ends = ~in_drawdown & in_drawdown.shift(1).fillna(False)
        
        return {
            'max_drawdown': round(max_drawdown, 2),
            'current_drawdown': round(current_drawdown, 2),
            'total_trades': len(df),
        }
    
    def calculate_risk_metrics(self) -> Dict:
        """Calculate comprehensive risk metrics."""
        df = self.get_closed_trades()
        
        if df.empty or 'pnl' not in df.columns:
            return {}
        
        pnl = df['pnl']
        
        # Basic stats
        total_pnl = pnl.sum()
        avg_pnl = pnl.mean()
        std_pnl = pnl.std()
        
        # Win/Loss metrics
        wins = pnl[pnl > 0]
        losses = pnl[pnl <= 0]
        
        win_rate = len(wins) / len(pnl) * 100 if len(pnl) > 0 else 0
        avg_win = wins.mean() if len(wins) > 0 else 0
        avg_loss = losses.mean() if len(losses) > 0 else 0
        
        # Profit factor
        gross_profit = wins.sum() if len(wins) > 0 else 0
        gross_loss = abs(losses.sum()) if len(losses) > 0 else 1
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else 0
        
        # Sharpe-like ratio (assuming daily)
        sharpe = (avg_pnl / std_pnl) if std_pnl > 0 else 0
        
        # Expectancy
        expectancy = (win_rate/100 * avg_win) + ((100-win_rate)/100 * avg_loss)
        
        return {
            'total_pnl': round(total_pnl, 2),
            'total_trades': len(pnl),
            'win_rate': round(win_rate, 1),
            'profit_factor': round(profit_factor, 2),
            'avg_win': round(avg_win, 2),
            'avg_loss': round(avg_loss, 2),
            'sharpe_ratio': round(sharpe, 2),
            'expectancy': round(expectancy, 2),
            'best_trade': round(pnl.max(), 2),
            'worst_trade': round(pnl.min(), 2),
            'std_pnl': round(std_pnl, 2),
        }
    
    # ==================== PATTERN RECOGNITION ====================
    
    def identify_winning_patterns(self) -> List[Dict]:
        """Identify patterns in winning trades."""
        df = self.get_closed_trades()
        
        if df.empty:
            return []
        
        patterns = []
        
        # Best performing hour
        hourly = self.hourly_performance()
        if not hourly.empty:
            best_hour = hourly.loc[hourly['total_pnl'].idxmax()]
            patterns.append({
                'pattern': 'Best Trading Hour',
                'value': f"{int(best_hour['hour'])}:00",
                'pnl': best_hour['total_pnl'],
                'win_rate': best_hour['win_rate'],
            })
        
        # Best performing symbol
        symbol_perf = self.symbol_performance()
        if not symbol_perf.empty:
            best_symbol = symbol_perf.iloc[0]
            patterns.append({
                'pattern': 'Best Symbol',
                'value': best_symbol['symbol'],
                'pnl': best_symbol['total_pnl'],
                'win_rate': best_symbol['win_rate'],
            })
        
        # Best performing side
        strategy_perf = self.strategy_performance()
        if not strategy_perf.empty:
            best_strategy = strategy_perf.iloc[0]
            patterns.append({
                'pattern': 'Best Direction',
                'value': best_strategy['strategy'],
                'pnl': best_strategy['total_pnl'],
                'win_rate': best_strategy['win_rate'],
            })
        
        return patterns
    
    def get_losing_streaks(self) -> List[Dict]:
        """Identify losing streaks."""
        df = self.get_closed_trades()
        
        if df.empty or 'pnl' not in df.columns:
            return []
        
        df = df.sort_values('exit_time')
        df['is_loss'] = df['pnl'] <= 0
        
        streaks = []
        current_streak = 0
        streak_start = None
        
        for idx, row in df.iterrows():
            if row['is_loss']:
                if current_streak == 0:
                    streak_start = row['entry_time']
                current_streak += 1
            else:
                if current_streak >= 3:  # Only track streaks of 3+
                    streaks.append({
                        'length': current_streak,
                        'start': streak_start,
                        'end': row['entry_time'],
                    })
                current_streak = 0
        
        return sorted(streaks, key=lambda x: x['length'], reverse=True)[:5]
    
    # ==================== REPORTS ====================
    
    def generate_daily_report(self) -> Dict:
        """Generate daily trading report."""
        today = datetime.now().strftime('%Y-%m-%d')
        df = self.get_closed_trades()
        
        if 'exit_time' in df.columns:
            df = df[df['exit_time'].dt.strftime('%Y-%m-%d') == today]
        
        if df.empty:
            return {'date': today, 'trades': 0, 'pnl': 0}
        
        return {
            'date': today,
            'trades': len(df),
            'wins': len(df[df['pnl'] > 0]),
            'losses': len(df[df['pnl'] <= 0]),
            'pnl': round(df['pnl'].sum(), 2),
            'best_trade': round(df['pnl'].max(), 2),
            'worst_trade': round(df['pnl'].min(), 2),
        }
    
    def generate_summary_report(self) -> str:
        """Generate text summary report."""
        metrics = self.calculate_risk_metrics()
        drawdown = self.calculate_drawdown()
        patterns = self.identify_winning_patterns()
        
        report = []
        report.append("=" * 50)
        report.append("TRADEBOT PERFORMANCE REPORT")
        report.append("=" * 50)
        report.append("")
        
        # Overall metrics
        report.append("📊 OVERALL PERFORMANCE")
        report.append(f"  Total Trades: {metrics.get('total_trades', 0)}")
        report.append(f"  Total PnL: ${metrics.get('total_pnl', 0):,.2f}")
        report.append(f"  Win Rate: {metrics.get('win_rate', 0)}%")
        report.append(f"  Profit Factor: {metrics.get('profit_factor', 0)}")
        report.append("")
        
        # Risk metrics
        report.append("⚠️ RISK METRICS")
        report.append(f"  Max Drawdown: ${drawdown.get('max_drawdown', 0):,.2f}")
        report.append(f"  Sharpe Ratio: {metrics.get('sharpe_ratio', 0)}")
        report.append(f"  Expectancy: ${metrics.get('expectancy', 0):,.2f}")
        report.append("")
        
        # Patterns
        if patterns:
            report.append("🎯 WINNING PATTERNS")
            for p in patterns:
                report.append(f"  {p['pattern']}: {p['value']} (${p['pnl']:,.2f}, {p['win_rate']}% WR)")
        
        report.append("")
        report.append("=" * 50)
        
        return "\n".join(report)


# CLI usage
if __name__ == "__main__":
    analytics = TradeAnalytics()
    
    print("\n📊 Strategy Performance:")
    print(analytics.strategy_performance().to_string())
    
    print("\n💹 Symbol Performance:")
    print(analytics.symbol_performance().to_string())
    
    print("\n⏰ Hourly Performance:")
    print(analytics.hourly_performance().to_string())
    
    print("\n📈 Risk Metrics:")
    for k, v in analytics.calculate_risk_metrics().items():
        print(f"  {k}: {v}")
    
    print("\n" + analytics.generate_summary_report())
