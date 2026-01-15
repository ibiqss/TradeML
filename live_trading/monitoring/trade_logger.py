"""
Trade Logger - SQLite Database

Logs all trades for analysis and tracking.
"""

import sqlite3
from typing import Optional, List, Dict
from datetime import datetime
from pathlib import Path
import json
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TradeLogger:
    """
    SQLite-based trade logging.
    
    Logs:
    - Trade entries/exits
    - P&L tracking
    - Performance metrics
    """
    
    def __init__(self, db_path: str = "data/trades.db"):
        self.db_path = db_path
        # Ensure data directory exists
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_db()
    
    def _init_db(self):
        """Initialize database tables."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Trades table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT NOT NULL,
                side TEXT NOT NULL,
                entry_price REAL NOT NULL,
                exit_price REAL,
                quantity REAL NOT NULL,
                stop_loss REAL,
                take_profit REAL,
                entry_time TEXT NOT NULL,
                exit_time TEXT,
                pnl REAL,
                pnl_pct REAL,
                exit_reason TEXT,
                status TEXT DEFAULT 'open'
            )
        ''')
        
        # Daily summary table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS daily_summary (
                date TEXT PRIMARY KEY,
                trades_count INTEGER,
                wins INTEGER,
                losses INTEGER,
                total_pnl REAL,
                max_drawdown REAL
            )
        ''')
        
        conn.commit()
        conn.close()
        logger.info(f"✅ Trade database initialized: {self.db_path}")
    
    def log_entry(
        self,
        symbol: str,
        side: str,
        entry_price: float,
        quantity: float,
        stop_loss: float,
        take_profit: float,
    ) -> int:
        """Log trade entry, returns trade ID."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO trades (symbol, side, entry_price, quantity, stop_loss, take_profit, entry_time, status)
            VALUES (?, ?, ?, ?, ?, ?, ?, 'open')
        ''', (symbol, side, entry_price, quantity, stop_loss, take_profit, datetime.now().isoformat()))
        
        trade_id = cursor.lastrowid
        conn.commit()
        conn.close()
        
        logger.info(f"📝 Trade logged: ID={trade_id} {side} {symbol} @ {entry_price}")
        return trade_id
    
    def log_exit(
        self,
        trade_id: int,
        exit_price: float,
        pnl: float,
        pnl_pct: float,
        reason: str,
    ):
        """Log trade exit."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            UPDATE trades 
            SET exit_price = ?, exit_time = ?, pnl = ?, pnl_pct = ?, exit_reason = ?, status = 'closed'
            WHERE id = ?
        ''', (exit_price, datetime.now().isoformat(), pnl, pnl_pct, reason, trade_id))
        
        conn.commit()
        conn.close()
        
        logger.info(f"📝 Trade closed: ID={trade_id} PnL=${pnl:+.2f}")
    
    def get_open_trades(self) -> List[Dict]:
        """Get all open trades."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        
        cursor.execute("SELECT * FROM trades WHERE status = 'open'")
        rows = cursor.fetchall()
        conn.close()
        
        return [dict(row) for row in rows]
    
    def get_today_stats(self) -> Dict:
        """Get today's trading statistics."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        today = datetime.now().strftime('%Y-%m-%d')
        
        cursor.execute('''
            SELECT 
                COUNT(*) as trades,
                SUM(CASE WHEN pnl > 0 THEN 1 ELSE 0 END) as wins,
                SUM(CASE WHEN pnl <= 0 THEN 1 ELSE 0 END) as losses,
                COALESCE(SUM(pnl), 0) as total_pnl
            FROM trades 
            WHERE status = 'closed' AND date(exit_time) = ?
        ''', (today,))
        
        row = cursor.fetchone()
        conn.close()
        
        return {
            'date': today,
            'trades': row[0] or 0,
            'wins': row[1] or 0,
            'losses': row[2] or 0,
            'total_pnl': row[3] or 0,
            'win_rate': (row[1] / row[0] * 100) if row[0] else 0,
        }
    
    def get_all_time_stats(self) -> Dict:
        """Get all-time statistics."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT 
                COUNT(*) as trades,
                SUM(CASE WHEN pnl > 0 THEN 1 ELSE 0 END) as wins,
                COALESCE(SUM(pnl), 0) as total_pnl,
                COALESCE(AVG(pnl), 0) as avg_pnl,
                COALESCE(MAX(pnl), 0) as best_trade,
                COALESCE(MIN(pnl), 0) as worst_trade
            FROM trades WHERE status = 'closed'
        ''')
        
        row = cursor.fetchone()
        conn.close()
        
        return {
            'total_trades': row[0] or 0,
            'wins': row[1] or 0,
            'total_pnl': row[2] or 0,
            'avg_pnl': row[3] or 0,
            'best_trade': row[4] or 0,
            'worst_trade': row[5] or 0,
            'win_rate': (row[1] / row[0] * 100) if row[0] else 0,
        }
