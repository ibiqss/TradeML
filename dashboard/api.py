"""
Dashboard API Module

FastAPI endpoints for the trading dashboard.
"""

from typing import Optional
from datetime import datetime

try:
    from fastapi import FastAPI, HTTPException
    from fastapi.middleware.cors import CORSMiddleware
    from pydantic import BaseModel
except ImportError:
    # Placeholder for when FastAPI is not installed
    FastAPI = None
    HTTPException = Exception
    BaseModel = object


# Create FastAPI app
if FastAPI:
    app = FastAPI(
        title="Trading Bot Dashboard",
        description="API for monitoring algorithmic trading bot",
        version="1.0.0",
    )
    
    # Add CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
else:
    app = None


# Shared state (would be replaced by proper state management)
_state = {
    'portfolio': None,
    'engine': None,
    'strategy': None,
}


def set_engine(engine) -> None:
    """Set engine reference for dashboard."""
    _state['engine'] = engine
    if hasattr(engine, 'portfolio'):
        _state['portfolio'] = engine.portfolio
    if hasattr(engine, 'strategy'):
        _state['strategy'] = engine.strategy


# Pydantic models for API
if FastAPI:
    class PortfolioResponse(BaseModel):
        equity: float
        cash: float
        unrealized_pnl: float
        realized_pnl: float
        total_pnl: float
        return_pct: float
        drawdown: float
        positions_count: int
    
    class PositionResponse(BaseModel):
        symbol: str
        side: str
        quantity: float
        entry_price: float
        current_price: float
        unrealized_pnl: float
        unrealized_pnl_pct: float
    
    class TradeResponse(BaseModel):
        trade_id: str
        symbol: str
        side: str
        entry_price: float
        exit_price: float
        quantity: float
        pnl: float
        pnl_pct: float
        entry_time: datetime
        exit_time: Optional[datetime]


# API Endpoints
if app:
    @app.get("/")
    async def root():
        """Root endpoint."""
        return {
            "name": "Trading Bot Dashboard",
            "status": "running",
            "timestamp": datetime.utcnow().isoformat(),
        }
    
    @app.get("/health")
    async def health():
        """Health check endpoint."""
        return {"status": "healthy"}
    
    @app.get("/portfolio", response_model=PortfolioResponse)
    async def get_portfolio():
        """Get current portfolio state."""
        portfolio = _state.get('portfolio')
        if not portfolio:
            raise HTTPException(status_code=404, detail="Portfolio not initialized")
        
        summary = portfolio.summary()
        return PortfolioResponse(**summary)
    
    @app.get("/positions")
    async def get_positions():
        """Get all open positions."""
        portfolio = _state.get('portfolio')
        if not portfolio:
            raise HTTPException(status_code=404, detail="Portfolio not initialized")
        
        positions = []
        for symbol, position in portfolio.positions.items():
            positions.append({
                "symbol": position.symbol,
                "side": position.side.value,
                "quantity": position.quantity,
                "entry_price": position.entry_price,
                "current_price": position.current_price,
                "unrealized_pnl": position.unrealized_pnl,
                "unrealized_pnl_pct": position.unrealized_pnl_pct,
            })
        
        return {"positions": positions}
    
    @app.get("/trades")
    async def get_trades(limit: int = 50):
        """Get recent trades."""
        portfolio = _state.get('portfolio')
        if not portfolio:
            raise HTTPException(status_code=404, detail="Portfolio not initialized")
        
        trades = []
        for trade in portfolio.closed_trades[-limit:]:
            trades.append({
                "trade_id": trade.trade_id,
                "symbol": trade.symbol,
                "side": trade.side.value,
                "entry_price": trade.entry_price,
                "exit_price": trade.exit_price,
                "quantity": trade.quantity,
                "pnl": trade.pnl,
                "pnl_pct": trade.pnl_pct,
                "entry_time": trade.entry_time.isoformat(),
                "exit_time": trade.exit_time.isoformat() if trade.exit_time else None,
            })
        
        return {"trades": trades}
    
    @app.get("/equity-curve")
    async def get_equity_curve():
        """Get equity curve data."""
        portfolio = _state.get('portfolio')
        if not portfolio:
            raise HTTPException(status_code=404, detail="Portfolio not initialized")
        
        curve = []
        for snapshot in portfolio.get_equity_curve():
            curve.append({
                "timestamp": snapshot.timestamp.isoformat(),
                "equity": snapshot.equity,
            })
        
        return {"equity_curve": curve}
    
    @app.get("/strategy")
    async def get_strategy_info():
        """Get current strategy information."""
        strategy = _state.get('strategy')
        if not strategy:
            raise HTTPException(status_code=404, detail="Strategy not initialized")
        
        return {
            "name": strategy.name,
            "params": strategy.params,
            "symbols": strategy.symbols,
            "timeframe": strategy.timeframe,
        }
    
    @app.post("/stop")
    async def stop_trading():
        """Stop the trading engine."""
        engine = _state.get('engine')
        if engine and hasattr(engine, 'stop'):
            engine.stop()
            return {"status": "stopped"}
        return {"status": "no engine"}
