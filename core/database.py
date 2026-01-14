"""
Database Module

SQLite persistence for trades, orders, positions, and equity snapshots.
Enables recovery on bot restart and trade history logging.
"""

import sqlite3
from pathlib import Path
from datetime import datetime
from typing import List, Optional, Dict, Any
from contextlib import contextmanager
import json

from core.models import Order, Trade
from core.enums import Side, OrderType, OrderStatus


class Database:
    """
    SQLite database for trading state persistence.
    
    Tables:
    - orders: All orders placed
    - trades: Completed trades
    - positions: Open positions
    - equity_snapshots: Periodic equity recordings
    - signals: Strategy signals for analysis
    """
    
    def __init__(self, db_path: str = "data/trading.db"):
        """
        Initialize database.
        
        Args:
            db_path: Path to SQLite database file
        """
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        
        self._init_tables()
    
    @contextmanager
    def _get_conn(self):
        """Get database connection context manager."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()
    
    def _init_tables(self) -> None:
        """Create tables if they don't exist."""
        with self._get_conn() as conn:
            cursor = conn.cursor()
            
            # Orders table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS orders (
                    order_id TEXT PRIMARY KEY,
                    symbol TEXT NOT NULL,
                    side TEXT NOT NULL,
                    order_type TEXT NOT NULL,
                    quantity REAL NOT NULL,
                    price REAL,
                    stop_price REAL,
                    status TEXT NOT NULL,
                    filled_quantity REAL DEFAULT 0,
                    average_price REAL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    exchange_order_id TEXT,
                    strategy_name TEXT,
                    metadata TEXT
                )
            """)
            
            # Trades table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS trades (
                    trade_id TEXT PRIMARY KEY,
                    symbol TEXT NOT NULL,
                    side TEXT NOT NULL,
                    entry_price REAL NOT NULL,
                    exit_price REAL NOT NULL,
                    quantity REAL NOT NULL,
                    pnl REAL NOT NULL,
                    pnl_pct REAL NOT NULL,
                    commission REAL DEFAULT 0,
                    entry_time TEXT NOT NULL,
                    exit_time TEXT,
                    strategy_name TEXT,
                    metadata TEXT
                )
            """)
            
            # Positions table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS positions (
                    symbol TEXT PRIMARY KEY,
                    side TEXT NOT NULL,
                    quantity REAL NOT NULL,
                    entry_price REAL NOT NULL,
                    current_price REAL NOT NULL,
                    unrealized_pnl REAL NOT NULL,
                    entry_time TEXT NOT NULL,
                    stop_loss REAL,
                    take_profit REAL,
                    trailing_stop REAL,
                    strategy_name TEXT
                )
            """)
            
            # Equity snapshots
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS equity_snapshots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    equity REAL NOT NULL,
                    cash REAL NOT NULL,
                    unrealized_pnl REAL NOT NULL,
                    realized_pnl REAL NOT NULL,
                    positions_count INTEGER NOT NULL
                )
            """)
            
            # Signals table (for analysis)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS signals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    side TEXT NOT NULL,
                    strategy_name TEXT NOT NULL,
                    signal_strength REAL,
                    approved INTEGER NOT NULL,
                    rejection_reason TEXT,
                    metadata TEXT
                )
            """)
            
            # Bot state table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS bot_state (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
            """)
    
    # ==================== Orders ====================
    
    def save_order(self, order: Order, strategy_name: str = "", metadata: dict = None) -> None:
        """Save or update order."""
        with self._get_conn() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT OR REPLACE INTO orders 
                (order_id, symbol, side, order_type, quantity, price, stop_price,
                 status, filled_quantity, average_price, created_at, updated_at,
                 exchange_order_id, strategy_name, metadata)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                order.order_id,
                order.symbol,
                order.side.value,
                order.order_type.value,
                order.quantity,
                order.price,
                order.stop_price,
                order.status.value,
                order.filled_quantity,
                order.average_price,
                order.created_at.isoformat(),
                order.updated_at.isoformat(),
                order.exchange_order_id,
                strategy_name,
                json.dumps(metadata or {}),
            ))
    
    def get_order(self, order_id: str) -> Optional[Dict]:
        """Get order by ID."""
        with self._get_conn() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM orders WHERE order_id = ?", (order_id,))
            row = cursor.fetchone()
            return dict(row) if row else None
    
    def get_pending_orders(self) -> List[Dict]:
        """Get all pending orders."""
        with self._get_conn() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT * FROM orders 
                WHERE status IN ('PENDING', 'SUBMITTED', 'PARTIALLY_FILLED')
            """)
            return [dict(row) for row in cursor.fetchall()]
    
    # ==================== Trades ====================
    
    def save_trade(self, trade: Trade, strategy_name: str = "", metadata: dict = None) -> None:
        """Save completed trade."""
        with self._get_conn() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT OR REPLACE INTO trades
                (trade_id, symbol, side, entry_price, exit_price, quantity,
                 pnl, pnl_pct, commission, entry_time, exit_time, strategy_name, metadata)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                trade.trade_id,
                trade.symbol,
                trade.side.value,
                trade.entry_price,
                trade.exit_price,
                trade.quantity,
                trade.pnl,
                trade.pnl_pct,
                trade.commission,
                trade.entry_time.isoformat(),
                trade.exit_time.isoformat() if trade.exit_time else None,
                strategy_name,
                json.dumps(metadata or {}),
            ))
    
    def get_trades(self, limit: int = 100, symbol: str = None) -> List[Dict]:
        """Get recent trades."""
        with self._get_conn() as conn:
            cursor = conn.cursor()
            if symbol:
                cursor.execute("""
                    SELECT * FROM trades WHERE symbol = ?
                    ORDER BY exit_time DESC LIMIT ?
                """, (symbol, limit))
            else:
                cursor.execute("""
                    SELECT * FROM trades ORDER BY exit_time DESC LIMIT ?
                """, (limit,))
            return [dict(row) for row in cursor.fetchall()]
    
    def get_trade_stats(self, days: int = 30) -> Dict:
        """Get trade statistics for past N days."""
        with self._get_conn() as conn:
            cursor = conn.cursor()
            cutoff = datetime.utcnow().isoformat()[:10]  # Simplified
            
            cursor.execute("""
                SELECT 
                    COUNT(*) as total_trades,
                    SUM(CASE WHEN pnl > 0 THEN 1 ELSE 0 END) as winning_trades,
                    SUM(pnl) as total_pnl,
                    AVG(pnl) as avg_pnl,
                    MAX(pnl) as best_trade,
                    MIN(pnl) as worst_trade
                FROM trades
            """)
            row = cursor.fetchone()
            
            return {
                'total_trades': row['total_trades'] or 0,
                'winning_trades': row['winning_trades'] or 0,
                'win_rate': (row['winning_trades'] or 0) / max(row['total_trades'] or 1, 1) * 100,
                'total_pnl': row['total_pnl'] or 0,
                'avg_pnl': row['avg_pnl'] or 0,
                'best_trade': row['best_trade'] or 0,
                'worst_trade': row['worst_trade'] or 0,
            }
    
    # ==================== Positions ====================
    
    def save_position(self, position) -> None:
        """Save or update position."""
        with self._get_conn() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT OR REPLACE INTO positions
                (symbol, side, quantity, entry_price, current_price, unrealized_pnl,
                 entry_time, stop_loss, take_profit, trailing_stop, strategy_name)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                position.symbol,
                position.side.value,
                position.quantity,
                position.entry_price,
                position.current_price,
                position.unrealized_pnl,
                position.entry_time.isoformat(),
                getattr(position, 'stop_loss', None),
                getattr(position, 'take_profit', None),
                getattr(position, 'trailing_stop', None),
                getattr(position, 'strategy_name', ''),
            ))
    
    def delete_position(self, symbol: str) -> None:
        """Delete position (when closed)."""
        with self._get_conn() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM positions WHERE symbol = ?", (symbol,))
    
    def get_positions(self) -> List[Dict]:
        """Get all open positions."""
        with self._get_conn() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM positions")
            return [dict(row) for row in cursor.fetchall()]
    
    # ==================== Equity ====================
    
    def save_equity_snapshot(self, equity: float, cash: float, 
                             unrealized_pnl: float, realized_pnl: float,
                             positions_count: int) -> None:
        """Save equity snapshot."""
        with self._get_conn() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO equity_snapshots
                (timestamp, equity, cash, unrealized_pnl, realized_pnl, positions_count)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (
                datetime.utcnow().isoformat(),
                equity,
                cash,
                unrealized_pnl,
                realized_pnl,
                positions_count,
            ))
    
    def get_equity_curve(self, limit: int = 1000) -> List[Dict]:
        """Get recent equity snapshots."""
        with self._get_conn() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT * FROM equity_snapshots
                ORDER BY timestamp DESC LIMIT ?
            """, (limit,))
            return [dict(row) for row in cursor.fetchall()][::-1]
    
    # ==================== Signals ====================
    
    def save_signal(self, symbol: str, side: str, strategy_name: str,
                    signal_strength: float, approved: bool,
                    rejection_reason: str = "", metadata: dict = None) -> None:
        """Save signal for analysis."""
        with self._get_conn() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO signals
                (timestamp, symbol, side, strategy_name, signal_strength,
                 approved, rejection_reason, metadata)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                datetime.utcnow().isoformat(),
                symbol,
                side,
                strategy_name,
                signal_strength,
                1 if approved else 0,
                rejection_reason,
                json.dumps(metadata or {}),
            ))
    
    # ==================== Bot State ====================
    
    def save_state(self, key: str, value: Any) -> None:
        """Save bot state value."""
        with self._get_conn() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT OR REPLACE INTO bot_state (key, value, updated_at)
                VALUES (?, ?, ?)
            """, (key, json.dumps(value), datetime.utcnow().isoformat()))
    
    def get_state(self, key: str, default: Any = None) -> Any:
        """Get bot state value."""
        with self._get_conn() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT value FROM bot_state WHERE key = ?", (key,))
            row = cursor.fetchone()
            if row:
                return json.loads(row['value'])
            return default
    
    def clear_state(self) -> None:
        """Clear all bot state."""
        with self._get_conn() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM bot_state")


# Global database instance
_db: Optional[Database] = None


def get_database(db_path: str = "data/trading.db") -> Database:
    """Get or create database instance."""
    global _db
    if _db is None:
        _db = Database(db_path)
    return _db
