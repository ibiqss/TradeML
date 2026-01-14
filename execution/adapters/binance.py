"""
Binance Exchange Adapter

Implements the ExchangeAdapter interface for Binance.
"""

from typing import Optional
import asyncio

from core.models import Order
from core.enums import OrderStatus, OrderType, Side
from execution.executor import ExchangeAdapter


class BinanceAdapter(ExchangeAdapter):
    """
    Binance exchange adapter.
    
    Connects to Binance API for live trading.
    """
    
    def __init__(self, config: dict):
        """
        Initialize Binance adapter.
        
        Args:
            config: Exchange configuration with api_key, api_secret, etc.
        """
        self.config = config
        self.api_key = config.get('api_key', '')
        self.api_secret = config.get('api_secret', '')
        self.testnet = config.get('testnet', True)
        self.base_url = config.get('base_url', 'https://testnet.binance.vision')
        
        self._client = None
        self._connected = False
    
    @property
    def name(self) -> str:
        """Exchange name."""
        return "binance"
    
    async def connect(self) -> bool:
        """
        Connect to Binance API.
        
        Returns:
            True if connected successfully
        """
        try:
            # In production, initialize the Binance client here
            # from binance import AsyncClient
            # self._client = await AsyncClient.create(
            #     api_key=self.api_key,
            #     api_secret=self.api_secret,
            #     testnet=self.testnet
            # )
            self._connected = True
            return True
        except Exception as e:
            print(f"Failed to connect to Binance: {e}")
            return False
    
    async def disconnect(self) -> None:
        """Disconnect from Binance API."""
        if self._client:
            # await self._client.close_connection()
            pass
        self._connected = False
    
    async def submit_order(self, order: Order) -> Optional[str]:
        """
        Submit order to Binance.
        
        Args:
            order: Order to submit
            
        Returns:
            Exchange order ID if successful
        """
        if not self._connected:
            raise RuntimeError("Not connected to Binance")
        
        try:
            # Map order type
            binance_type = self._map_order_type(order.order_type)
            binance_side = "BUY" if order.side == Side.BUY else "SELL"
            
            # In production:
            # if order.order_type == OrderType.MARKET:
            #     result = await self._client.create_order(
            #         symbol=order.symbol,
            #         side=binance_side,
            #         type=binance_type,
            #         quantity=order.quantity,
            #     )
            # else:
            #     result = await self._client.create_order(
            #         symbol=order.symbol,
            #         side=binance_side,
            #         type=binance_type,
            #         quantity=order.quantity,
            #         price=str(order.price),
            #         timeInForce='GTC',
            #     )
            # return result['orderId']
            
            # Placeholder for development
            return f"BN-{order.order_id}"
            
        except Exception as e:
            print(f"Failed to submit order to Binance: {e}")
            return None
    
    async def cancel_order(self, order_id: str, symbol: str) -> bool:
        """
        Cancel order on Binance.
        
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
            # await self._client.cancel_order(
            #     symbol=symbol,
            #     orderId=order_id,
            # )
            return True
        except Exception as e:
            print(f"Failed to cancel order: {e}")
            return False
    
    async def get_order_status(self, order_id: str, symbol: str) -> Optional[Order]:
        """
        Get order status from Binance.
        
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
            # result = await self._client.get_order(
            #     symbol=symbol,
            #     orderId=order_id,
            # )
            # 
            # status = self._map_status(result['status'])
            # return Order(
            #     order_id=order_id,
            #     symbol=symbol,
            #     status=status,
            #     filled_quantity=float(result['executedQty']),
            #     average_price=float(result.get('avgPrice', 0)),
            # )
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
            # account = await self._client.get_account()
            # for balance in account['balances']:
            #     if balance['asset'] == asset:
            #         return float(balance['free'])
            return 0.0
        except Exception as e:
            print(f"Failed to get balance: {e}")
            return 0.0
    
    def _map_order_type(self, order_type: OrderType) -> str:
        """Map internal order type to Binance order type."""
        mapping = {
            OrderType.MARKET: "MARKET",
            OrderType.LIMIT: "LIMIT",
            OrderType.STOP: "STOP_LOSS",
            OrderType.STOP_LIMIT: "STOP_LOSS_LIMIT",
        }
        return mapping.get(order_type, "MARKET")
    
    def _map_status(self, binance_status: str) -> OrderStatus:
        """Map Binance status to internal status."""
        mapping = {
            "NEW": OrderStatus.SUBMITTED,
            "PARTIALLY_FILLED": OrderStatus.PARTIALLY_FILLED,
            "FILLED": OrderStatus.FILLED,
            "CANCELED": OrderStatus.CANCELLED,
            "REJECTED": OrderStatus.REJECTED,
            "EXPIRED": OrderStatus.EXPIRED,
        }
        return mapping.get(binance_status, OrderStatus.PENDING)
