"""
Modular Trading Bot - Entry Point

Supports three trading modes:
- backtest: Historical data simulation
- paper: Live data, simulated execution  
- live: Live data, real execution
"""

import click
import yaml
from pathlib import Path


def load_config(config_path: str) -> dict:
    """Load YAML configuration file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


@click.group()
@click.option('--config', '-c', default='config/settings.yaml', help='Path to config file')
@click.pass_context
def cli(ctx, config):
    """Modular Trading Bot - Algorithmic Trading Framework"""
    ctx.ensure_object(dict)
    config_path = Path(config)
    if config_path.exists():
        ctx.obj['config'] = load_config(config)
    else:
        ctx.obj['config'] = {}


@cli.command()
@click.option('--strategy', '-s', required=True, help='Strategy name to run')
@click.option('--symbol', default='BTCUSDT', help='Trading symbol')
@click.option('--start', default=None, help='Start date (YYYY-MM-DD)')
@click.option('--end', default=None, help='End date (YYYY-MM-DD)')
@click.pass_context
def backtest(ctx, strategy, symbol, start, end):
    """Run backtest with historical data."""
    from engine.backtest_engine import BacktestEngine
    from utils.logger import setup_logger
    
    logger = setup_logger('backtest')
    logger.info(f"Starting backtest: strategy={strategy}, symbol={symbol}")
    
    engine = BacktestEngine(
        config=ctx.obj['config'],
        strategy_name=strategy,
        symbol=symbol,
        start_date=start,
        end_date=end
    )
    
    results = engine.run()
    logger.info(f"Backtest completed. Results: {results}")


@cli.command()
@click.option('--strategy', '-s', required=True, help='Strategy name to run')
@click.option('--symbol', default='BTCUSDT', help='Trading symbol')
@click.pass_context
def paper(ctx, strategy, symbol):
    """Run paper trading with live data."""
    from engine.paper_engine import PaperEngine
    from utils.logger import setup_logger
    
    logger = setup_logger('paper')
    logger.info(f"Starting paper trading: strategy={strategy}, symbol={symbol}")
    
    engine = PaperEngine(
        config=ctx.obj['config'],
        strategy_name=strategy,
        symbol=symbol
    )
    
    engine.run()


@cli.command()
@click.option('--strategy', '-s', required=True, help='Strategy name to run')
@click.option('--symbol', default='BTCUSDT', help='Trading symbol')
@click.option('--exchange', '-e', required=True, help='Exchange to trade on')
@click.pass_context
def live(ctx, strategy, symbol, exchange):
    """Run live trading."""
    from engine.live_engine import LiveEngine
    from utils.logger import setup_logger
    
    logger = setup_logger('live')
    logger.info(f"Starting live trading: strategy={strategy}, symbol={symbol}, exchange={exchange}")
    
    # Safety confirmation
    if not click.confirm('⚠️  You are about to start LIVE trading. Continue?'):
        logger.info("Live trading cancelled by user")
        return
    
    engine = LiveEngine(
        config=ctx.obj['config'],
        strategy_name=strategy,
        symbol=symbol,
        exchange=exchange
    )
    
    engine.run()


@cli.command()
@click.option('--host', default='127.0.0.1', help='Dashboard host')
@click.option('--port', default=8000, help='Dashboard port')
def dashboard(host, port):
    """Start the web dashboard."""
    import uvicorn
    from dashboard.api import app
    
    uvicorn.run(app, host=host, port=port)


if __name__ == '__main__':
    cli()
