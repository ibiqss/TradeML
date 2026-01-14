"""
Genetic Algorithm Strategy Optimizer
Evolves trading strategy parameters to find optimal configuration

Uses DEAP library for genetic algorithm implementation
"""

import random
import numpy as np
import pandas as pd
import ccxt
from ta.trend import EMAIndicator
from ta.momentum import RSIIndicator
from deap import base, creator, tools, algorithms
from concurrent.futures import ProcessPoolExecutor
import warnings
warnings.filterwarnings('ignore')


# ==================== CONFIGURATION ====================
SYMBOL = 'BTC/USDT'
TIMEFRAME = '5m'
LIMIT = 1000
INITIAL_CAPITAL = 10000

# GA Parameters
POPULATION_SIZE = 50
GENERATIONS = 30
CROSSOVER_PROB = 0.7
MUTATION_PROB = 0.2

# Parameter ranges for optimization
PARAM_RANGES = {
    'ema_fast': (5, 20),        # EMA fast period
    'ema_slow': (15, 50),       # EMA slow period
    'rsi_period': (5, 20),      # RSI period
    'rsi_buy': (20, 45),        # RSI buy threshold
    'rsi_sell': (55, 80),       # RSI sell threshold
    'take_profit': (0.3, 2.0),  # TP percentage
    'stop_loss': (0.2, 1.5),    # SL percentage
}


# ==================== DATA FETCHING ====================
def fetch_data():
    """Fetch historical data from Binance."""
    print(f"Fetching {SYMBOL} data...")
    exchange = ccxt.binance({'enableRateLimit': True})
    ohlcv = exchange.fetch_ohlcv(SYMBOL, TIMEFRAME, limit=LIMIT)
    
    df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
    df.set_index('timestamp', inplace=True)
    
    print(f"✓ Fetched {len(df)} candles")
    return df


# ==================== BACKTEST FUNCTION ====================
def backtest_strategy(params, df):
    """
    Backtest strategy with given parameters.
    
    Args:
        params: [ema_fast, ema_slow, rsi_period, rsi_buy, rsi_sell, tp, sl]
        df: OHLCV DataFrame
        
    Returns:
        Fitness score (return %, sharpe ratio combined)
    """
    ema_fast = int(params[0])
    ema_slow = int(params[1])
    rsi_period = int(params[2])
    rsi_buy = params[3]
    rsi_sell = params[4]
    take_profit = params[5] / 100  # Convert to decimal
    stop_loss = params[6] / 100
    
    # Validate parameters
    if ema_fast >= ema_slow:
        return (-100,)  # Invalid: fast EMA must be smaller
    if rsi_buy >= rsi_sell:
        return (-100,)  # Invalid: buy threshold must be lower
    
    # Calculate indicators
    df_bt = df.copy()
    try:
        df_bt['ema_fast'] = EMAIndicator(df_bt['close'], window=ema_fast).ema_indicator()
        df_bt['ema_slow'] = EMAIndicator(df_bt['close'], window=ema_slow).ema_indicator()
        df_bt['rsi'] = RSIIndicator(df_bt['close'], window=rsi_period).rsi()
    except:
        return (-100,)
    
    df_bt.dropna(inplace=True)
    
    if len(df_bt) < 50:
        return (-100,)
    
    # Generate signals
    df_bt['signal'] = 0
    buy_cond = (df_bt['ema_fast'] > df_bt['ema_slow']) & (df_bt['rsi'] < rsi_buy)
    sell_cond = (df_bt['ema_fast'] < df_bt['ema_slow']) | (df_bt['rsi'] > rsi_sell)
    df_bt.loc[buy_cond, 'signal'] = 1
    df_bt.loc[sell_cond, 'signal'] = -1
    
    # Backtest
    capital = INITIAL_CAPITAL
    position = None
    trades = []
    
    for i in range(len(df_bt)):
        row = df_bt.iloc[i]
        price = row['close']
        signal = row['signal']
        
        if position:
            entry = position['entry']
            qty = position['qty']
            pnl_pct = (price - entry) / entry
            
            # Check SL/TP
            if pnl_pct <= -stop_loss:
                exit_price = entry * (1 - stop_loss)
                capital += exit_price * qty
                trades.append(pnl_pct)
                position = None
            elif pnl_pct >= take_profit:
                exit_price = entry * (1 + take_profit)
                capital += exit_price * qty
                trades.append(pnl_pct)
                position = None
            elif signal == -1:
                capital += price * qty
                trades.append(pnl_pct)
                position = None
        
        elif signal == 1 and capital > 0:
            qty = capital / price
            position = {'entry': price, 'qty': qty}
            capital = 0
    
    # Close remaining
    if position:
        final_price = df_bt.iloc[-1]['close']
        pnl_pct = (final_price - position['entry']) / position['entry']
        capital += final_price * position['qty']
        trades.append(pnl_pct)
    
    # Calculate metrics
    total_return = (capital - INITIAL_CAPITAL) / INITIAL_CAPITAL * 100
    
    if len(trades) < 3:
        return (-50,)  # Not enough trades
    
    # Win rate bonus
    wins = sum(1 for t in trades if t > 0)
    win_rate = wins / len(trades) if trades else 0
    
    # Sharpe-like ratio (simplified)
    trade_returns = np.array(trades)
    if trade_returns.std() > 0:
        sharpe = trade_returns.mean() / trade_returns.std() * np.sqrt(len(trades))
    else:
        sharpe = 0
    
    # Combined fitness: return + sharpe + win_rate bonus
    fitness = total_return + (sharpe * 5) + (win_rate * 10)
    
    return (fitness,)


# ==================== GENETIC ALGORITHM SETUP ====================
def setup_ga():
    """Setup DEAP genetic algorithm."""
    # Create fitness class (maximize)
    creator.create("FitnessMax", base.Fitness, weights=(1.0,))
    creator.create("Individual", list, fitness=creator.FitnessMax)
    
    toolbox = base.Toolbox()
    
    # Gene generators for each parameter
    toolbox.register("ema_fast", random.randint, *PARAM_RANGES['ema_fast'])
    toolbox.register("ema_slow", random.randint, *PARAM_RANGES['ema_slow'])
    toolbox.register("rsi_period", random.randint, *PARAM_RANGES['rsi_period'])
    toolbox.register("rsi_buy", random.uniform, *PARAM_RANGES['rsi_buy'])
    toolbox.register("rsi_sell", random.uniform, *PARAM_RANGES['rsi_sell'])
    toolbox.register("take_profit", random.uniform, *PARAM_RANGES['take_profit'])
    toolbox.register("stop_loss", random.uniform, *PARAM_RANGES['stop_loss'])
    
    # Individual generator
    def create_individual():
        return creator.Individual([
            toolbox.ema_fast(),
            toolbox.ema_slow(),
            toolbox.rsi_period(),
            toolbox.rsi_buy(),
            toolbox.rsi_sell(),
            toolbox.take_profit(),
            toolbox.stop_loss(),
        ])
    
    toolbox.register("individual", create_individual)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    
    # Genetic operators
    toolbox.register("mate", tools.cxTwoPoint)
    toolbox.register("mutate", mutate_individual)
    toolbox.register("select", tools.selTournament, tournsize=3)
    
    return toolbox


def mutate_individual(individual):
    """Custom mutation that respects parameter ranges."""
    param_idx = random.randint(0, len(individual) - 1)
    
    ranges = [
        PARAM_RANGES['ema_fast'],
        PARAM_RANGES['ema_slow'],
        PARAM_RANGES['rsi_period'],
        PARAM_RANGES['rsi_buy'],
        PARAM_RANGES['rsi_sell'],
        PARAM_RANGES['take_profit'],
        PARAM_RANGES['stop_loss'],
    ]
    
    min_val, max_val = ranges[param_idx]
    
    # Integer for first 3 params, float for rest
    if param_idx < 3:
        individual[param_idx] = random.randint(int(min_val), int(max_val))
    else:
        individual[param_idx] = random.uniform(min_val, max_val)
    
    return (individual,)


# ==================== MAIN OPTIMIZATION ====================
def run_optimization():
    """Run genetic algorithm optimization."""
    print("=" * 60)
    print("GENETIC ALGORITHM STRATEGY OPTIMIZER")
    print("=" * 60)
    
    # Fetch data
    df = fetch_data()
    
    # Setup GA
    toolbox = setup_ga()
    
    # Create evaluation function with data
    def evaluate(individual):
        return backtest_strategy(individual, df)
    
    toolbox.register("evaluate", evaluate)
    
    # Create initial population
    print(f"\nInitializing population of {POPULATION_SIZE} individuals...")
    population = toolbox.population(n=POPULATION_SIZE)
    
    # Statistics
    stats = tools.Statistics(lambda ind: ind.fitness.values)
    stats.register("avg", np.mean)
    stats.register("max", np.max)
    stats.register("min", np.min)
    
    hof = tools.HallOfFame(5)  # Keep best 5
    
    # Run evolution
    print(f"\nEvolving for {GENERATIONS} generations...")
    print("-" * 60)
    
    population, logbook = algorithms.eaSimple(
        population, toolbox,
        cxpb=CROSSOVER_PROB,
        mutpb=MUTATION_PROB,
        ngen=GENERATIONS,
        stats=stats,
        halloffame=hof,
        verbose=True
    )
    
    # Results
    print("\n" + "=" * 60)
    print("OPTIMIZATION RESULTS")
    print("=" * 60)
    
    best = hof[0]
    print(f"\n🏆 BEST PARAMETERS FOUND:")
    print(f"   EMA Fast:     {int(best[0])}")
    print(f"   EMA Slow:     {int(best[1])}")
    print(f"   RSI Period:   {int(best[2])}")
    print(f"   RSI Buy:      {best[3]:.1f}")
    print(f"   RSI Sell:     {best[4]:.1f}")
    print(f"   Take Profit:  {best[5]:.2f}%")
    print(f"   Stop Loss:    {best[6]:.2f}%")
    print(f"\n   Fitness Score: {best.fitness.values[0]:.2f}")
    
    # Validate best result
    print("\n" + "-" * 60)
    print("Validating best strategy...")
    
    validate_strategy(best, df)
    
    return best, hof


def validate_strategy(params, df):
    """Run full backtest on best params and show detailed results."""
    ema_fast = int(params[0])
    ema_slow = int(params[1])
    rsi_period = int(params[2])
    rsi_buy = params[3]
    rsi_sell = params[4]
    take_profit = params[5] / 100
    stop_loss = params[6] / 100
    
    # Calculate indicators
    df_bt = df.copy()
    df_bt['ema_fast'] = EMAIndicator(df_bt['close'], window=ema_fast).ema_indicator()
    df_bt['ema_slow'] = EMAIndicator(df_bt['close'], window=ema_slow).ema_indicator()
    df_bt['rsi'] = RSIIndicator(df_bt['close'], window=rsi_period).rsi()
    df_bt.dropna(inplace=True)
    
    # Signals
    buy_cond = (df_bt['ema_fast'] > df_bt['ema_slow']) & (df_bt['rsi'] < rsi_buy)
    sell_cond = (df_bt['ema_fast'] < df_bt['ema_slow']) | (df_bt['rsi'] > rsi_sell)
    df_bt['signal'] = 0
    df_bt.loc[buy_cond, 'signal'] = 1
    df_bt.loc[sell_cond, 'signal'] = -1
    
    # Full backtest
    capital = INITIAL_CAPITAL
    position = None
    trades = []
    
    for i in range(len(df_bt)):
        row = df_bt.iloc[i]
        price = row['close']
        signal = row['signal']
        
        if position:
            entry = position['entry']
            qty = position['qty']
            pnl_pct = (price - entry) / entry
            
            exit_reason = None
            exit_price = None
            
            if pnl_pct <= -stop_loss:
                exit_price = entry * (1 - stop_loss)
                exit_reason = 'SL'
            elif pnl_pct >= take_profit:
                exit_price = entry * (1 + take_profit)
                exit_reason = 'TP'
            elif signal == -1:
                exit_price = price
                exit_reason = 'Signal'
            
            if exit_reason:
                pnl = (exit_price - entry) * qty
                capital += exit_price * qty
                trades.append({
                    'entry': entry,
                    'exit': exit_price,
                    'pnl': pnl,
                    'pnl_pct': (exit_price - entry) / entry * 100,
                    'reason': exit_reason
                })
                position = None
        
        elif signal == 1 and capital > 0:
            qty = capital / price
            position = {'entry': price, 'qty': qty, 'time': row.name}
            capital = 0
    
    # Close remaining
    if position:
        final_price = df_bt.iloc[-1]['close']
        pnl = (final_price - position['entry']) * position['qty']
        capital += final_price * position['qty']
        trades.append({
            'entry': position['entry'],
            'exit': final_price,
            'pnl': pnl,
            'pnl_pct': (final_price - position['entry']) / position['entry'] * 100,
            'reason': 'EOD'
        })
    
    # Calculate final metrics
    total_return = (capital - INITIAL_CAPITAL) / INITIAL_CAPITAL * 100
    wins = [t for t in trades if t['pnl'] > 0]
    losses = [t for t in trades if t['pnl'] <= 0]
    
    print(f"\n📊 VALIDATED PERFORMANCE:")
    print(f"   Initial Capital:  ${INITIAL_CAPITAL:,.2f}")
    print(f"   Final Capital:    ${capital:,.2f}")
    print(f"   Total Return:     {total_return:.2f}%")
    print(f"\n   Total Trades:     {len(trades)}")
    print(f"   Winning Trades:   {len(wins)}")
    print(f"   Losing Trades:    {len(losses)}")
    print(f"   Win Rate:         {len(wins)/len(trades)*100:.1f}%" if trades else "   Win Rate:         N/A")
    
    if wins:
        print(f"   Avg Win:          ${np.mean([t['pnl'] for t in wins]):.2f}")
    if losses:
        print(f"   Avg Loss:         ${np.mean([t['pnl'] for t in losses]):.2f}")
    
    # Profit factor
    gross_profit = sum(t['pnl'] for t in wins) if wins else 0
    gross_loss = abs(sum(t['pnl'] for t in losses)) if losses else 0
    pf = gross_profit / gross_loss if gross_loss > 0 else 0
    print(f"   Profit Factor:    {pf:.2f}")
    
    print("\n" + "=" * 60)


if __name__ == "__main__":
    try:
        run_optimization()
    except KeyboardInterrupt:
        print("\n\nOptimization stopped by user.")
