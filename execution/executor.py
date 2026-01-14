"""
Executor Module

Routes orders to appropriate exchange adapters and handles order lifecycle.
"""

from abc import ABC, abstractmethod
from typing import Optional, Dict, Type
from datetime import datetime

from core.events import (
    RiskApprovedEvent,
    OrderPlacedEvent,
    OrderFilledEvent,
    OrderCancelledEvent,
)
from core.models import Order
from core.enums import OrderStatus, TradingMode


class ExchangeAdapter(ABC):
    """
    Abstract base class for exchange adapters.
    
    Each exchange (Binance, Bybit, BIST) implements this interface.
    """
    
    @property
    @abstractmethod
    def name(self) -> str:
        """Exchange name."""
        pass
    
    @abstractmethod
    async def connect(self) -> bool:
        """Connect to exchange."""
        pass
    
    @abstractmethod
    async def disconnect(self) -> None:
        """Disconnect from exchange."""
        pass
    
    @abstractmethod
    async def submit_order(self, order: Order) -> Optional[str]:
        """
        Submit order to exchange.
        
        Args:
            order: Order to submit
            
        Returns:
            Exchange order ID if successful, None otherwise
        """
        pass
    
    @abstractmethod
    async def cancel_order(self, order_id: str, symbol: str) -> bool:
        """
        Cancel order on exchange.
        
        Args:
            order_id: Exchange order ID
            symbol: Trading symbol
            
        Returns:
            True if cancelled successfully
        """
        pass
    
    @abstractmethod
    async def get_order_status(self, order_id: str, symbol: str) -> Optional[Order]:
        """
        Get order status from exchange.
        
        Args:
            order_id: Exchange order ID
            symbol: Trading symbol
            
        Returns:
            Order with updated status
        """
        pass
    
    @abstractmethod
    async def get_balance(self, asset: str) -> float:
        """
        Get balance for asset.
        
        Args:
            asset: Asset symbol (e.g., 'USDT')
            
        Returns:
            Available balance
        """
        pass


class Executor:
    """
    Order executor that routes orders to exchange adapters.
    
    Handles:
    - Order creation from risk-approved events
    - Routing to correct exchange adapter
    - Order lifecycle management
    - Simulated fills for backtest/paper modes
    """
    
    def __init__(
        self,
        mode: TradingMode = TradingMode.BACKTEST,
        adapter: Optional[ExchangeAdapter] = None,
    ):
        """
        Initialize executor.
        
        Args:
            mode: Trading mode (backtest/paper/live)
            adapter: Exchange adapter for live trading
        """
        self.mode = mode
        self.adapter = adapter
        self.pending_orders: Dict[str, Order] = {}
        self._order_counter = 0
    
    def set_adapter(self, adapter: ExchangeAdapter) -> None:
        """Set exchange adapter."""
        self.adapter = adapter
    
    def execute(
        self,
        approved: RiskApprovedEvent,
        current_price: float
    ) -> tuple[OrderPlacedEvent, Optional[OrderFilledEvent]]:
        """
        Execute a risk-approved order.
        
        Args:
            approved: Risk-approved event
            current_price: Current market price
            
        Returns:
            Tuple of (OrderPlacedEvent, OrderFilledEvent or None)
        """
        # Create order
        self._order_counter += 1
        order = Order(
            order_id=f"ORD-{self._order_counter:06d}",
            symbol=approved.symbol,
            side=approved.side,
            order_type=approved.order_type,
            quantity=approved.approved_quantity,
            price=approved.limit_price,
            status=OrderStatus.PENDING,
        )
        
        # Create placed event
        placed_event = OrderPlacedEvent(
            order_id=order.order_id,
            symbol=order.symbol,
            side=order.side,
            order_type=order.order_type,
            quantity=order.quantity,
            price=order.price,
            exchange=self.adapter.name if self.adapter else "simulated",
        )
        
        # Handle based on mode
        if self.mode == TradingMode.LIVE:
            # Live mode - submit to exchange
            self.pending_orders[order.order_id] = order
            # Actual submission happens asynchronously
            return placed_event, None
        
        else:
            # Backtest/Paper mode - simulate immediate fill
            fill_event = self._simulate_fill(order, current_price)
            return placed_event, fill_event
    
    def _simulate_fill(
        self,
        order: Order,
        current_price: float,
        slippage: float = 0.0001  # 0.01% slippage
    ) -> OrderFilledEvent:
        """
        Simulate order fill for backtest/paper modes.
        
        Args:
            order: Order to fill
            current_price: Current price
            slippage: Simulated slippage percentage
            
        Returns:
            OrderFilledEvent
        """
        # Apply slippage
        if order.side.value == "BUY":
            fill_price = current_price * (1 + slippage)
        else:
            fill_price = current_price * (1 - slippage)
        
        # Simulate commission (0.1%)
        commission = order.quantity * fill_price * 0.001
        
        return OrderFilledEvent(
            order_id=order.order_id,
            symbol=order.symbol,
            side=order.side,
            filled_quantity=order.quantity,
            fill_price=fill_price,
            commission=commission,
        )
    
    async def submit_live_order(self, order: Order) -> Optional[str]:
        """
        Submit order to live exchange.
        
        Args:
            order: Order to submit
            
        Returns:
            Exchange order ID
        """
        if not self.adapter:
            raise RuntimeError("No exchange adapter configured for live trading")
        
        return await self.adapter.submit_order(order)
    
    async def cancel_order(self, order_id: str, symbol: str) -> bool:
        """
        Cancel pending order.
        
        Args:
            order_id: Order ID
            symbol: Trading symbol
            
        Returns:
            True if cancelled
        """
        if order_id in self.pending_orders:
            del self.pending_orders[order_id]
            
            if self.adapter and self.mode == TradingMode.LIVE:
                return await self.adapter.cancel_order(order_id, symbol)
            
            return True
        return False
    
    def reset(self) -> None:
        """Reset executor state."""
        self.pending_orders.clear()
        self._order_counter = 0
