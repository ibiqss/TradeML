"""
WebSocket Module

Manages WebSocket connections to exchanges.
"""

import asyncio
from abc import ABC, abstractmethod
from typing import Optional, Callable, Any
from datetime import datetime
import json


class WebSocketHandler(ABC):
    """Abstract base class for WebSocket handlers."""
    
    @abstractmethod
    async def on_message(self, message: dict) -> None:
        """Handle incoming message."""
        pass
    
    @abstractmethod
    async def on_connect(self) -> None:
        """Handle connection established."""
        pass
    
    @abstractmethod
    async def on_disconnect(self) -> None:
        """Handle disconnection."""
        pass
    
    @abstractmethod
    async def on_error(self, error: Exception) -> None:
        """Handle error."""
        pass


class ExchangeWebSocket:
    """
    WebSocket connection manager for exchange data.
    
    Features:
    - Auto-reconnection
    - Message parsing
    - Subscription management
    """
    
    def __init__(
        self,
        url: str,
        handler: Optional[WebSocketHandler] = None,
        ping_interval: int = 30,
        reconnect_delay: int = 5,
    ):
        """
        Initialize WebSocket connection.
        
        Args:
            url: WebSocket URL
            handler: Message handler
            ping_interval: Ping interval in seconds
            reconnect_delay: Reconnect delay in seconds
        """
        self.url = url
        self.handler = handler
        self.ping_interval = ping_interval
        self.reconnect_delay = reconnect_delay
        
        self._ws = None
        self._connected = False
        self._running = False
        self._subscriptions: set[str] = set()
        self._message_callbacks: list[Callable] = []
    
    async def connect(self) -> bool:
        """
        Connect to WebSocket.
        
        Returns:
            True if connected successfully
        """
        try:
            # In production, use websockets library:
            # import websockets
            # self._ws = await websockets.connect(self.url)
            
            self._connected = True
            self._running = True
            
            if self.handler:
                await self.handler.on_connect()
            
            # Start message loop
            # asyncio.create_task(self._receive_loop())
            # asyncio.create_task(self._ping_loop())
            
            return True
        except Exception as e:
            if self.handler:
                await self.handler.on_error(e)
            return False
    
    async def disconnect(self) -> None:
        """Disconnect from WebSocket."""
        self._running = False
        self._connected = False
        
        if self._ws:
            # await self._ws.close()
            pass
        
        if self.handler:
            await self.handler.on_disconnect()
    
    async def subscribe(self, channel: str, params: Optional[dict] = None) -> bool:
        """
        Subscribe to a channel.
        
        Args:
            channel: Channel name
            params: Subscription parameters
            
        Returns:
            True if subscribed
        """
        if not self._connected:
            return False
        
        self._subscriptions.add(channel)
        
        # Send subscription message
        message = {
            "method": "SUBSCRIBE",
            "params": [channel],
            "id": len(self._subscriptions),
        }
        
        if params:
            message.update(params)
        
        # await self.send(message)
        return True
    
    async def unsubscribe(self, channel: str) -> bool:
        """
        Unsubscribe from a channel.
        
        Args:
            channel: Channel name
            
        Returns:
            True if unsubscribed
        """
        if channel in self._subscriptions:
            self._subscriptions.discard(channel)
            
            message = {
                "method": "UNSUBSCRIBE",
                "params": [channel],
            }
            
            # await self.send(message)
            return True
        return False
    
    async def send(self, message: dict) -> None:
        """
        Send message to WebSocket.
        
        Args:
            message: Message to send
        """
        if self._ws and self._connected:
            # await self._ws.send(json.dumps(message))
            pass
    
    def add_callback(self, callback: Callable) -> None:
        """
        Add message callback.
        
        Args:
            callback: Callback function
        """
        self._message_callbacks.append(callback)
    
    async def _receive_loop(self) -> None:
        """Message receive loop."""
        while self._running:
            try:
                if self._ws:
                    # message = await self._ws.recv()
                    # data = json.loads(message)
                    # await self._handle_message(data)
                    pass
                await asyncio.sleep(0.1)
            except Exception as e:
                if self.handler:
                    await self.handler.on_error(e)
                await self._reconnect()
    
    async def _handle_message(self, data: dict) -> None:
        """Handle incoming message."""
        if self.handler:
            await self.handler.on_message(data)
        
        for callback in self._message_callbacks:
            try:
                if asyncio.iscoroutinefunction(callback):
                    await callback(data)
                else:
                    callback(data)
            except Exception:
                pass  # Log error in production
    
    async def _ping_loop(self) -> None:
        """Ping loop to keep connection alive."""
        while self._running:
            if self._connected:
                # await self.send({"ping": int(datetime.utcnow().timestamp() * 1000)})
                pass
            await asyncio.sleep(self.ping_interval)
    
    async def _reconnect(self) -> None:
        """Attempt to reconnect."""
        self._connected = False
        
        await asyncio.sleep(self.reconnect_delay)
        
        if await self.connect():
            # Resubscribe to channels
            for channel in self._subscriptions:
                await self.subscribe(channel)


class BinanceWebSocket(ExchangeWebSocket):
    """Binance-specific WebSocket handler."""
    
    def __init__(self, testnet: bool = True):
        url = (
            "wss://testnet.binance.vision/ws"
            if testnet
            else "wss://stream.binance.com:9443/ws"
        )
        super().__init__(url)
    
    async def subscribe_trade(self, symbol: str) -> None:
        """Subscribe to trade stream."""
        await self.subscribe(f"{symbol.lower()}@trade")
    
    async def subscribe_kline(self, symbol: str, interval: str = "1h") -> None:
        """Subscribe to kline/candlestick stream."""
        await self.subscribe(f"{symbol.lower()}@kline_{interval}")
    
    async def subscribe_ticker(self, symbol: str) -> None:
        """Subscribe to 24hr ticker stream."""
        await self.subscribe(f"{symbol.lower()}@ticker")


class BybitWebSocket(ExchangeWebSocket):
    """Bybit-specific WebSocket handler."""
    
    def __init__(self, testnet: bool = True):
        url = (
            "wss://stream-testnet.bybit.com/v5/public/spot"
            if testnet
            else "wss://stream.bybit.com/v5/public/spot"
        )
        super().__init__(url)
    
    async def subscribe_trade(self, symbol: str) -> None:
        """Subscribe to trade stream."""
        await self.subscribe(f"publicTrade.{symbol}")
    
    async def subscribe_kline(self, symbol: str, interval: str = "60") -> None:
        """Subscribe to kline stream."""
        await self.subscribe(f"kline.{interval}.{symbol}")
