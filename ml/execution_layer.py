"""
Execution Layer

Simulates realistic order execution with:
- Partial fills
- Order rejection
- Slippage and latency
- Order lifecycle state machine
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
import random
import uuid


class OrderState(Enum):
    """Order lifecycle states."""
    PENDING = "pending"          # Created, not sent
    SUBMITTED = "submitted"      # Sent to exchange
    ACKNOWLEDGED = "acknowledged" # Exchange received
    PARTIALLY_FILLED = "partially_filled"
    FILLED = "filled"
    CANCELLED = "cancelled"
    REJECTED = "rejected"
    EXPIRED = "expired"


class OrderType(Enum):
    """Order types."""
    MARKET = "market"
    LIMIT = "limit"
    STOP = "stop"
    STOP_LIMIT = "stop_limit"


class OrderSide(Enum):
    """Order side."""
    BUY = "buy"
    SELL = "sell"


@dataclass
class Order:
    """Order representation with full lifecycle."""
    id: str
    symbol: str
    side: OrderSide
    order_type: OrderType
    quantity: float
    price: Optional[float] = None  # For limit orders
    stop_price: Optional[float] = None  # For stop orders
    
    # State
    state: OrderState = OrderState.PENDING
    filled_quantity: float = 0.0
    avg_fill_price: float = 0.0
    
    # Timestamps
    created_at: datetime = field(default_factory=datetime.now)
    submitted_at: Optional[datetime] = None
    filled_at: Optional[datetime] = None
    
    # Fills
    fills: List[Dict] = field(default_factory=list)
    
    # Rejection reason
    rejection_reason: Optional[str] = None


@dataclass
class ExecutionConfig:
    """Execution simulation configuration."""
    # Latency (milliseconds)
    min_latency_ms: int = 10
    max_latency_ms: int = 100
    
    # Slippage
    base_slippage_pct: float = 0.0001  # 1 bps
    vol_slippage_factor: float = 0.5   # Slippage increases with vol
    size_slippage_factor: float = 0.1  # Slippage increases with size
    
    # Partial fills
    partial_fill_probability: float = 0.1
    min_fill_pct: float = 0.3
    
    # Rejection
    rejection_probability: float = 0.01
    rejection_reasons: List[str] = field(default_factory=lambda: [
        "Insufficient margin",
        "Price moved too fast",
        "Order size exceeds limit",
        "Market closed",
    ])
    
    # Spread
    base_spread_pct: float = 0.0001
    max_spread_pct: float = 0.001


class ExecutionSimulator:
    """
    Realistic Order Execution Simulator.
    
    Simulates:
    1. Latency between order submit and fill
    2. Slippage based on volatility and order size
    3. Partial fills for large orders
    4. Order rejections
    5. Spread widening during volatility
    """
    
    def __init__(self, config: ExecutionConfig = None):
        self.config = config or ExecutionConfig()
        self.pending_orders: Dict[str, Order] = {}
        self.completed_orders: List[Order] = []
        self.current_volatility: float = 1.0
    
    def create_order(
        self,
        symbol: str,
        side: OrderSide,
        quantity: float,
        order_type: OrderType = OrderType.MARKET,
        price: Optional[float] = None,
        stop_price: Optional[float] = None,
    ) -> Order:
        """Create a new order."""
        order = Order(
            id=str(uuid.uuid4())[:8],
            symbol=symbol,
            side=side,
            order_type=order_type,
            quantity=quantity,
            price=price,
            stop_price=stop_price,
        )
        
        self.pending_orders[order.id] = order
        return order
    
    def submit_order(self, order: Order, current_price: float) -> Order:
        """
        Submit order and simulate execution.
        """
        order.state = OrderState.SUBMITTED
        order.submitted_at = datetime.now()
        
        # Simulate latency
        latency_ms = random.randint(
            self.config.min_latency_ms,
            self.config.max_latency_ms
        )
        
        # Check for rejection
        if random.random() < self.config.rejection_probability:
            order.state = OrderState.REJECTED
            order.rejection_reason = random.choice(self.config.rejection_reasons)
            self._complete_order(order)
            return order
        
        order.state = OrderState.ACKNOWLEDGED
        
        # Execute based on order type
        if order.order_type == OrderType.MARKET:
            self._execute_market_order(order, current_price)
        elif order.order_type == OrderType.LIMIT:
            self._execute_limit_order(order, current_price)
        
        return order
    
    def _execute_market_order(self, order: Order, current_price: float) -> None:
        """Execute market order with slippage."""
        
        # Calculate slippage
        slippage = self._calculate_slippage(order, current_price)
        
        # Apply slippage
        if order.side == OrderSide.BUY:
            fill_price = current_price * (1 + slippage)
        else:
            fill_price = current_price * (1 - slippage)
        
        # Check for partial fill
        if random.random() < self.config.partial_fill_probability:
            # Partial fill
            fill_pct = random.uniform(
                self.config.min_fill_pct,
                0.9
            )
            fill_qty = order.quantity * fill_pct
            
            order.fills.append({
                'quantity': fill_qty,
                'price': fill_price,
                'timestamp': datetime.now(),
            })
            order.filled_quantity = fill_qty
            order.avg_fill_price = fill_price
            order.state = OrderState.PARTIALLY_FILLED
            
            # Second fill for remaining
            remaining = order.quantity - fill_qty
            second_slippage = slippage * 1.2  # Slightly worse
            
            if order.side == OrderSide.BUY:
                second_price = current_price * (1 + second_slippage)
            else:
                second_price = current_price * (1 - second_slippage)
            
            order.fills.append({
                'quantity': remaining,
                'price': second_price,
                'timestamp': datetime.now(),
            })
            order.filled_quantity = order.quantity
            order.avg_fill_price = (
                fill_qty * fill_price + remaining * second_price
            ) / order.quantity
            order.state = OrderState.FILLED
        else:
            # Full fill
            order.fills.append({
                'quantity': order.quantity,
                'price': fill_price,
                'timestamp': datetime.now(),
            })
            order.filled_quantity = order.quantity
            order.avg_fill_price = fill_price
            order.state = OrderState.FILLED
        
        order.filled_at = datetime.now()
        self._complete_order(order)
    
    def _execute_limit_order(self, order: Order, current_price: float) -> None:
        """Execute limit order (simplified)."""
        if order.price is None:
            order.state = OrderState.REJECTED
            order.rejection_reason = "No price specified for limit order"
            self._complete_order(order)
            return
        
        # Check if limit price is reached
        can_fill = False
        
        if order.side == OrderSide.BUY:
            can_fill = current_price <= order.price
        else:
            can_fill = current_price >= order.price
        
        if can_fill:
            # Fill at limit price (best case)
            order.fills.append({
                'quantity': order.quantity,
                'price': order.price,
                'timestamp': datetime.now(),
            })
            order.filled_quantity = order.quantity
            order.avg_fill_price = order.price
            order.state = OrderState.FILLED
            order.filled_at = datetime.now()
            self._complete_order(order)
        # Else order remains pending
    
    def _calculate_slippage(self, order: Order, current_price: float) -> float:
        """
        Calculate realistic slippage.
        
        Factors:
        - Base slippage
        - Volatility (higher vol = more slippage)
        - Order size (larger = more slippage)
        """
        base = self.config.base_slippage_pct
        
        # Volatility component
        vol_component = base * self.config.vol_slippage_factor * (self.current_volatility - 1)
        
        # Size component (assuming $1M is "large")
        order_value = order.quantity * current_price
        size_factor = min(order_value / 1_000_000, 1.0)
        size_component = base * self.config.size_slippage_factor * size_factor
        
        total_slippage = base + vol_component + size_component
        
        # Add random noise
        noise = random.uniform(-0.5, 0.5) * base
        total_slippage += noise
        
        return max(0, total_slippage)
    
    def _complete_order(self, order: Order) -> None:
        """Move order to completed."""
        if order.id in self.pending_orders:
            del self.pending_orders[order.id]
        self.completed_orders.append(order)
    
    def update_volatility(self, volatility_ratio: float) -> None:
        """Update current volatility for slippage calculation."""
        self.current_volatility = volatility_ratio
    
    def get_spread(self) -> float:
        """Get current bid-ask spread."""
        base = self.config.base_spread_pct
        vol_spread = base * (self.current_volatility - 1) * 0.5
        
        spread = base + vol_spread
        return min(spread, self.config.max_spread_pct)
    
    def get_execution_cost(self, order: Order) -> float:
        """Get total execution cost (slippage + spread)."""
        if order.state != OrderState.FILLED:
            return 0.0
        
        # Implicit cost from slippage
        if order.side == OrderSide.BUY:
            expected_price = order.price or order.avg_fill_price
            slippage_cost = (order.avg_fill_price - expected_price) / expected_price
        else:
            expected_price = order.price or order.avg_fill_price
            slippage_cost = (expected_price - order.avg_fill_price) / expected_price
        
        # Add spread cost
        spread_cost = self.get_spread() / 2  # Half spread per side
        
        return slippage_cost + spread_cost
    
    def get_execution_report(self) -> Dict:
        """Get execution statistics."""
        if not self.completed_orders:
            return {}
        
        filled = [o for o in self.completed_orders if o.state == OrderState.FILLED]
        rejected = [o for o in self.completed_orders if o.state == OrderState.REJECTED]
        partial = [o for o in self.completed_orders 
                   if o.state == OrderState.PARTIALLY_FILLED]
        
        costs = [self.get_execution_cost(o) for o in filled]
        
        return {
            'total_orders': len(self.completed_orders),
            'filled': len(filled),
            'rejected': len(rejected),
            'partial_fills': len(partial),
            'rejection_rate': len(rejected) / len(self.completed_orders) * 100,
            'avg_execution_cost': np.mean(costs) * 100 if costs else 0,
            'max_execution_cost': max(costs) * 100 if costs else 0,
        }
