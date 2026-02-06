# -*- coding: utf-8 -*-
"""
Trade Logger - Clean logging for trade tracking

Features:
- Proper CSV logging with clear format
- Trade summary generation
- Daily/Weekly reports
"""

import csv
import json
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional
import logging

logger = logging.getLogger(__name__)


class TradeLogger:
    """Centralized trade logging system."""
    
    def __init__(self, log_dir: Path = None):
        self.log_dir = log_dir or Path(__file__).parent.parent.parent / "logs"
        self.log_dir.mkdir(exist_ok=True)
        self._init_csv()
    
    def _get_csv_path(self) -> Path:
        return self.log_dir / f"trades_{datetime.now().strftime('%Y%m%d')}.csv"
    
    def _init_csv(self):
        """Initialize CSV with headers if needed."""
        csv_path = self._get_csv_path()
        if not csv_path.exists():
            with open(csv_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow([
                    'timestamp', 'type', 'strategy', 'side', 
                    'entry_price', 'exit_price', 'size', 
                    'sl', 'tp', 'pnl', 'pnl_pct', 
                    'duration_min', 'exit_reason', 'balance_after'
                ])
    
    def log_entry(self, data: Dict):
        """Log trade entry."""
        self._write_row({
            'timestamp': datetime.now().isoformat(),
            'type': 'ENTRY',
            **data
        })
    
    def log_exit(self, data: Dict):
        """Log trade exit."""
        self._write_row({
            'timestamp': datetime.now().isoformat(),
            'type': 'EXIT',
            **data
        })
    
    def _write_row(self, data: Dict):
        """Write row to CSV."""
        csv_path = self._get_csv_path()
        with open(csv_path, 'a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([
                data.get('timestamp', ''),
                data.get('type', ''),
                data.get('strategy', ''),
                data.get('side', ''),
                round(data.get('entry_price', 0), 2),
                round(data.get('exit_price', 0), 2),
                round(data.get('size', 0), 6),
                round(data.get('sl', 0), 2),
                round(data.get('tp', 0), 2),
                round(data.get('pnl', 0), 2),
                round(data.get('pnl_pct', 0), 2),
                round(data.get('duration_min', 0), 1),
                data.get('exit_reason', ''),
                round(data.get('balance_after', 0), 2),
            ])
    
    def get_summary(self, days: int = 1) -> Dict:
        """Get trade summary for last N days."""
        import glob
        import pandas as pd
        
        csv_files = sorted(glob.glob(str(self.log_dir / "trades_*.csv")))[-days:]
        
        if not csv_files:
            return {'trades': 0, 'pnl': 0}
        
        all_trades = []
        for f in csv_files:
            try:
                df = pd.read_csv(f)
                all_trades.append(df)
            except:
                pass
        
        if not all_trades:
            return {'trades': 0, 'pnl': 0}
        
        trades = pd.concat(all_trades, ignore_index=True)
        exits = trades[trades['type'] == 'EXIT']
        
        if len(exits) == 0:
            return {'trades': 0, 'pnl': 0}
        
        wins = exits[exits['pnl'] > 0]
        losses = exits[exits['pnl'] <= 0]
        
        return {
            'trades': len(exits),
            'wins': len(wins),
            'losses': len(losses),
            'win_rate': len(wins) / len(exits) * 100,
            'pnl': exits['pnl'].sum(),
            'avg_win': wins['pnl'].mean() if len(wins) > 0 else 0,
            'avg_loss': losses['pnl'].mean() if len(losses) > 0 else 0,
        }
    
    def print_summary(self, days: int = 1):
        """Print formatted trade summary."""
        summary = self.get_summary(days)
        
        print("=" * 60)
        print(f"TRADE SUMMARY (Last {days} day(s))")
        print("=" * 60)
        print(f"Trades: {summary.get('trades', 0)}")
        print(f"Wins: {summary.get('wins', 0)} | Losses: {summary.get('losses', 0)}")
        print(f"Win Rate: {summary.get('win_rate', 0):.1f}%")
        print(f"Total PnL: ${summary.get('pnl', 0):+,.2f}")
        print(f"Avg Win: ${summary.get('avg_win', 0):+,.2f}")
        print(f"Avg Loss: ${summary.get('avg_loss', 0):+,.2f}")
        print("=" * 60)


# Singleton instance
_logger_instance = None

def get_trade_logger() -> TradeLogger:
    """Get trade logger singleton."""
    global _logger_instance
    if _logger_instance is None:
        _logger_instance = TradeLogger()
    return _logger_instance
