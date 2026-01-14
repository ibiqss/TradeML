"""
Order Manager Module

Manages order state tracking and fill matching.
"""

from typing import Dict, List, Optional
from datetime import datetime
from dataclasses import dataclass, field

from core.models import Order
from core.enums import OrderStatus, Side, OrderType


@dataclass
class OrderBook:
    """Simple order book for tracking pending orders."""
    buy_orders: List[Order] = field(default_factory=list)
    sell_orders: List[Order] = field(default_factory=list)
    
    def add(self, order: Order) -> None:
        """Add order to book."""
        if order.side == Side.BUY:
            self.buy_orders.append(order)
            # Sort by price descending (best bid first)
            self.buy_orders.sort(key=lambda o: o.price or 0, reverse=True)
        else:
            self.sell_orders.append(order)
            # Sort by price ascending (best ask first)
            self.sell_orders.sort(key=lambda o: o.price or float('inf'))
    
    def remove(self, order_id: str) -> Optional[Order]:
        """Remove order from book."""
        for orders in [self.buy_orders, self.sell_orders]:
            for i, order in enumerate(orders):
                if order.order_id == order_id:
                    return orders.pop(i)
        return None
    
    @property
    def best_bid(self) -> Optional[float]:
        """Get best bid price."""
        if self.buy_orders and self.buy_orders[0].price:
            return self.buy_orders[0].price
        return None
    
    @property
    def best_ask(self) -> Optional[float]:
        """Get best ask price."""
        if self.sell_orders and self.sell_orders[0].price:
            return self.sell_orders[0].price
        return None


class OrderManager:
    """
    Order manager tracks all orders and their states.
    
    Responsibilities:
    - Track pending/active orders
    - Match fills to orders
    - Maintain order history
    - For backtest: simulate limit order fills
    """
    
    def __init__(self):
        """Initialize order manager."""
        self.orders: Dict[str, Order] = {}
        self.order_book: Dict[str, OrderBook] = {}  # Per symbol
        self.filled_orders: List[Order] = []
        self.cancelled_orders: List[Order] = []
    
    def add_order(self, order: Order) -> None:
        """
        Add new order to tracking.
        
        Args:
            order: Order to track
        """
        self.orders[order.order_id] = order
        
        # Add limit orders to book
        if order.order_type == OrderType.LIMIT:
            if order.symbol not in self.order_book:
                self.order_book[order.symbol] = OrderBook()
            self.order_book[order.symbol].add(order)
    
    def update_order(self, order_id: str, **kwargs) -> Optional[Order]:
        """
        Update order fields.
        
        Args:
            order_id: Order ID
            **kwargs: Fields to update
            
        Returns:
            Updated order or None if not found
        """
        if order_id not in self.orders:
            return None
        
        order = self.orders[order_id]
        for key, value in kwargs.items():
            if hasattr(order, key):
                setattr(order, key, value)
        order.updated_at = datetime.utcnow()
        
        return order
    
    def fill_order(
        self,
        order_id: str,
        filled_quantity: float,
        fill_price: float
    ) -> Optional[Order]:
        """
        Record order fill.
        
        Args:
            order_id: Order ID
            filled_quantity: Quantity filled
            fill_price: Fill price
            
        Returns:
            Updated order or None
        """
        if order_id not in self.orders:
            return None
        
        order = self.orders[order_id]
        order.filled_quantity += filled_quantity
        
        # Update average price
        if order.average_price == 0:
            order.average_price = fill_price
        else:
            old_value = order.average_price * (order.filled_quantity - filled_quantity)
            new_value = fill_price * filled_quantity
            order.average_price = (old_value + new_value) / order.filled_quantity
        
        # Update status
        if order.filled_quantity >= order.quantity:
            order.status = OrderStatus.FILLED
            order.filled_quantity = order.quantity  # Cap at order quantity
            self.filled_orders.append(order)
            
            # Remove from order book
            if order.symbol in self.order_book:
                self.order_book[order.symbol].remove(order_id)
        else:
            order.status = OrderStatus.PARTIALLY_FILLED
        
        order.updated_at = datetime.utcnow()
        return order
    
    def cancel_order(self, order_id: str, reason: str = "") -> Optional[Order]:
        """
        Cancel order.
        
        Args:
            order_id: Order ID
            reason: Cancellation reason
            
        Returns:
            Cancelled order or None
        """
        if order_id not in self.orders:
            return None
        
        order = self.orders[order_id]
        order.status = OrderStatus.CANCELLED
        order.updated_at = datetime.utcnow()
        
        self.cancelled_orders.append(order)
        
        # Remove from order book
        if order.symbol in self.order_book:
            self.order_book[order.symbol].remove(order_id)
        
        return order
    
    def check_limit_fills(self, symbol: str, current_price: float) -> List[Order]:
        """
        Check if any limit orders should be filled at current price.
        Used in backtest mode.
        
        Args:
            symbol: Trading symbol
            current_price: Current market price
            
        Returns:
            List of orders that should be filled
        """
        to_fill = []
        
        if symbol not in self.order_book:
            return to_fill
        
        book = self.order_book[symbol]
        
        # Check buy orders (fill if price <= limit price)
        for order in book.buy_orders:
            if order.price and current_price <= order.price:
                to_fill.append(order)
        
        # Check sell orders (fill if price >= limit price)
        for order in book.sell_orders:
            if order.price and current_price >= order.price:
                to_fill.append(order)
        
        return to_fill
    
    def get_order(self, order_id: str) -> Optional[Order]:
        """Get order by ID."""
        return self.orders.get(order_id)
    
    def get_pending_orders(self, symbol: Optional[str] = None) -> List[Order]:
        """Get all pending orders, optionally filtered by symbol."""
        pending = [
            o for o in self.orders.values()
            if o.status in (OrderStatus.PENDING, OrderStatus.SUBMITTED, OrderStatus.PARTIALLY_FILLED)
        ]
        if symbol:
            pending = [o for o in pending if o.symbol == symbol]
        return pending
    
    def reset(self) -> None:
        """Reset order manager state."""
        self.orders.clear()
        self.order_book.clear()
        self.filled_orders.clear()
        self.cancelled_orders.clear()
