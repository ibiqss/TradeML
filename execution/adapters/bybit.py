"""
Bybit Exchange Adapter

Implements the ExchangeAdapter interface for Bybit.
"""

from typing import Optional

from core.models import Order
from core.enums import OrderStatus, OrderType, Side
from execution.executor import ExchangeAdapter


class BybitAdapter(ExchangeAdapter):
    """
    Bybit exchange adapter.
    
    Connects to Bybit API for live trading.
    """
    
    def __init__(self, config: dict):
        """
        Initialize Bybit adapter.
        
        Args:
            config: Exchange configuration with api_key, api_secret, etc.
        """
        self.config = config
        self.api_key = config.get('api_key', '')
        self.api_secret = config.get('api_secret', '')
        self.testnet = config.get('testnet', True)
        self.base_url = config.get('base_url', 'https://api-testnet.bybit.com')
        
        self._session = None
        self._connected = False
    
    @property
    def name(self) -> str:
        """Exchange name."""
        return "bybit"
    
    async def connect(self) -> bool:
        """
        Connect to Bybit API.
        
        Returns:
            True if connected successfully
        """
        try:
            # In production, initialize the Bybit client here
            # from pybit.unified_trading import HTTP
            # self._session = HTTP(
            #     testnet=self.testnet,
            #     api_key=self.api_key,
            #     api_secret=self.api_secret,
            # )
            self._connected = True
            return True
        except Exception as e:
            print(f"Failed to connect to Bybit: {e}")
            return False
    
    async def disconnect(self) -> None:
        """Disconnect from Bybit API."""
        self._session = None
        self._connected = False
    
    async def submit_order(self, order: Order) -> Optional[str]:
        """
        Submit order to Bybit.
        
        Args:
            order: Order to submit
            
        Returns:
            Exchange order ID if successful
        """
        if not self._connected:
            raise RuntimeError("Not connected to Bybit")
        
        try:
            # Map order parameters
            bybit_side = "Buy" if order.side == Side.BUY else "Sell"
            bybit_type = self._map_order_type(order.order_type)
            
            # In production:
            # result = self._session.place_order(
            #     category="spot",
            #     symbol=order.symbol,
            #     side=bybit_side,
            #     orderType=bybit_type,
            #     qty=str(order.quantity),
            #     price=str(order.price) if order.price else None,
            # )
            # 
            # if result['retCode'] == 0:
            #     return result['result']['orderId']
            # return None
            
            # Placeholder for development
            return f"BY-{order.order_id}"
            
        except Exception as e:
            print(f"Failed to submit order to Bybit: {e}")
            return None
    
    async def cancel_order(self, order_id: str, symbol: str) -> bool:
        """
        Cancel order on Bybit.
        
        Args:
            order_id: Exchange order ID
            symbol: Trading symbol
            
        Returns:
            True if cancelled successfully
        """
        if not self._connected:
            return False
        
        try:
            # In production:
            # result = self._session.cancel_order(
            #     category="spot",
            #     symbol=symbol,
            #     orderId=order_id,
            # )
            # return result['retCode'] == 0
            return True
        except Exception as e:
            print(f"Failed to cancel order: {e}")
            return False
    
    async def get_order_status(self, order_id: str, symbol: str) -> Optional[Order]:
        """
        Get order status from Bybit.
        
        Args:
            order_id: Exchange order ID
            symbol: Trading symbol
            
        Returns:
            Order with updated status
        """
        if not self._connected:
            return None
        
        try:
            # In production:
            # result = self._session.get_order_history(
            #     category="spot",
            #     symbol=symbol,
            #     orderId=order_id,
            # )
            # 
            # if result['retCode'] == 0 and result['result']['list']:
            #     order_data = result['result']['list'][0]
            #     return Order(
            #         order_id=order_id,
            #         symbol=symbol,
            #         status=self._map_status(order_data['orderStatus']),
            #         filled_quantity=float(order_data['cumExecQty']),
            #         average_price=float(order_data.get('avgPrice', 0)),
            #     )
            return None
        except Exception as e:
            print(f"Failed to get order status: {e}")
            return None
    
    async def get_balance(self, asset: str) -> float:
        """
        Get balance for asset.
        
        Args:
            asset: Asset symbol (e.g., 'USDT')
            
        Returns:
            Available balance
        """
        if not self._connected:
            return 0.0
        
        try:
            # In production:
            # result = self._session.get_wallet_balance(
            #     accountType="UNIFIED",
            #     coin=asset,
            # )
            # 
            # if result['retCode'] == 0:
            #     coins = result['result']['list'][0]['coin']
            #     for coin in coins:
            #         if coin['coin'] == asset:
            #             return float(coin['availableToWithdraw'])
            return 0.0
        except Exception as e:
            print(f"Failed to get balance: {e}")
            return 0.0
    
    def _map_order_type(self, order_type: OrderType) -> str:
        """Map internal order type to Bybit order type."""
        mapping = {
            OrderType.MARKET: "Market",
            OrderType.LIMIT: "Limit",
        }
        return mapping.get(order_type, "Market")
    
    def _map_status(self, bybit_status: str) -> OrderStatus:
        """Map Bybit status to internal status."""
        mapping = {
            "Created": OrderStatus.PENDING,
            "New": OrderStatus.SUBMITTED,
            "PartiallyFilled": OrderStatus.PARTIALLY_FILLED,
            "Filled": OrderStatus.FILLED,
            "Cancelled": OrderStatus.CANCELLED,
            "Rejected": OrderStatus.REJECTED,
        }
        return mapping.get(bybit_status, OrderStatus.PENDING)
