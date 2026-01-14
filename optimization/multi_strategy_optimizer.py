"""
Multi-Strategy Genetic Algorithm Optimizer

Optimizes all 3 strategies and finds the best parameters for each.
"""

import random
import numpy as np
import pandas as pd
import ccxt
from ta.trend import EMAIndicator
from ta.momentum import RSIIndicator
from deap import base, creator, tools, algorithms
import warnings
warnings.filterwarnings('ignore')


# ==================== CONFIGURATION ====================
SYMBOL = 'BTC/USDT'
TIMEFRAME = '5m'
LIMIT = 1000
INITIAL_CAPITAL = 10000

# GA Parameters
POPULATION_SIZE = 40
GENERATIONS = 25
CROSSOVER_PROB = 0.7
MUTATION_PROB = 0.2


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


# ==================== STRATEGY 1: EMA CROSS + RSI ====================
def backtest_ema_cross_rsi(params, df):
    """
    EMA Cross + RSI Strategy
    Params: [ema_fast, ema_slow, rsi_period, rsi_buy, rsi_sell, tp, sl]
    """
    ema_fast = int(params[0])
    ema_slow = int(params[1])
    rsi_period = int(params[2])
    rsi_buy = params[3]
    rsi_sell = params[4]
    take_profit = params[5] / 100
    stop_loss = params[6] / 100
    
    if ema_fast >= ema_slow or rsi_buy >= rsi_sell:
        return (-100,)
    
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
    
    # Signals: BUY when EMA9 > EMA21 AND RSI < threshold
    df_bt['signal'] = 0
    buy_cond = (df_bt['ema_fast'] > df_bt['ema_slow']) & (df_bt['rsi'] < rsi_buy)
    sell_cond = (df_bt['ema_fast'] < df_bt['ema_slow']) | (df_bt['rsi'] > rsi_sell)
    df_bt.loc[buy_cond, 'signal'] = 1
    df_bt.loc[sell_cond, 'signal'] = -1
    
    return run_backtest(df_bt, take_profit, stop_loss)


# ==================== STRATEGY 2: VWAP MEAN REVERSION ====================
def backtest_vwap(params, df):
    """
    VWAP Mean Reversion Strategy
    Params: [rsi_period, rsi_buy, rsi_sell, tp, sl]
    """
    rsi_period = int(params[0])
    rsi_buy = params[1]
    rsi_sell = params[2]
    take_profit = params[3] / 100
    stop_loss = params[4] / 100
    
    if rsi_buy >= rsi_sell:
        return (-100,)
    
    df_bt = df.copy()
    try:
        df_bt['rsi'] = RSIIndicator(df_bt['close'], window=rsi_period).rsi()
        
        # Calculate VWAP
        df_bt['tp'] = (df_bt['high'] + df_bt['low'] + df_bt['close']) / 3
        df_bt['tp_vol'] = df_bt['tp'] * df_bt['volume']
        df_bt['cum_tp_vol'] = df_bt['tp_vol'].cumsum()
        df_bt['cum_vol'] = df_bt['volume'].cumsum()
        df_bt['vwap'] = df_bt['cum_tp_vol'] / df_bt['cum_vol']
    except:
        return (-100,)
    
    df_bt.dropna(inplace=True)
    if len(df_bt) < 50:
        return (-100,)
    
    # Signals: BUY when price < VWAP AND RSI < threshold
    df_bt['signal'] = 0
    buy_cond = (df_bt['close'] < df_bt['vwap']) & (df_bt['rsi'] < rsi_buy)
    sell_cond = (df_bt['close'] > df_bt['vwap']) | (df_bt['rsi'] > rsi_sell)
    df_bt.loc[buy_cond, 'signal'] = 1
    df_bt.loc[sell_cond, 'signal'] = -1
    
    return run_backtest(df_bt, take_profit, stop_loss)


# ==================== STRATEGY 3: BOLLINGER + RSI ====================
def backtest_bollinger_rsi(params, df):
    """
    Bollinger Bands + RSI Strategy
    Params: [bb_length, bb_std, rsi_period, rsi_buy, rsi_sell, tp, sl]
    """
    bb_length = int(params[0])
    bb_std = params[1]
    rsi_period = int(params[2])
    rsi_buy = params[3]
    rsi_sell = params[4]
    take_profit = params[5] / 100
    stop_loss = params[6] / 100
    
    if rsi_buy >= rsi_sell:
        return (-100,)
    
    df_bt = df.copy()
    try:
        df_bt['rsi'] = RSIIndicator(df_bt['close'], window=rsi_period).rsi()
        
        # Calculate Bollinger Bands
        df_bt['bb_mid'] = df_bt['close'].rolling(window=bb_length).mean()
        df_bt['bb_std'] = df_bt['close'].rolling(window=bb_length).std()
        df_bt['bb_upper'] = df_bt['bb_mid'] + (bb_std * df_bt['bb_std'])
        df_bt['bb_lower'] = df_bt['bb_mid'] - (bb_std * df_bt['bb_std'])
    except:
        return (-100,)
    
    df_bt.dropna(inplace=True)
    if len(df_bt) < 50:
        return (-100,)
    
    # Signals: BUY when price <= lower band AND RSI < threshold
    df_bt['signal'] = 0
    buy_cond = (df_bt['close'] <= df_bt['bb_lower']) & (df_bt['rsi'] < rsi_buy)
    sell_cond = (df_bt['close'] >= df_bt['bb_upper']) | (df_bt['rsi'] > rsi_sell)
    df_bt.loc[buy_cond, 'signal'] = 1
    df_bt.loc[sell_cond, 'signal'] = -1
    
    return run_backtest(df_bt, take_profit, stop_loss)


# ==================== BACKTEST ENGINE ====================
def run_backtest(df_bt, take_profit, stop_loss):
    """Run backtest and return fitness score."""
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
    
    if position:
        final_price = df_bt.iloc[-1]['close']
        pnl_pct = (final_price - position['entry']) / position['entry']
        capital += final_price * position['qty']
        trades.append(pnl_pct)
    
    total_return = (capital - INITIAL_CAPITAL) / INITIAL_CAPITAL * 100
    
    if len(trades) < 3:
        return (-50,)
    
    wins = sum(1 for t in trades if t > 0)
    win_rate = wins / len(trades) if trades else 0
    
    trade_returns = np.array(trades)
    if trade_returns.std() > 0:
        sharpe = trade_returns.mean() / trade_returns.std() * np.sqrt(len(trades))
    else:
        sharpe = 0
    
    fitness = total_return + (sharpe * 5) + (win_rate * 10)
    return (fitness,)


# ==================== GA OPTIMIZATION ====================
def optimize_strategy(strategy_name, backtest_func, param_ranges, df):
    """Run GA optimization for a single strategy."""
    print(f"\n{'='*60}")
    print(f"OPTIMIZING: {strategy_name}")
    print(f"{'='*60}")
    
    # Clear previous DEAP classes
    if hasattr(creator, "FitnessMax"):
        del creator.FitnessMax
    if hasattr(creator, "Individual"):
        del creator.Individual
    
    creator.create("FitnessMax", base.Fitness, weights=(1.0,))
    creator.create("Individual", list, fitness=creator.FitnessMax)
    
    toolbox = base.Toolbox()
    
    # Create gene generators
    genes = []
    for i, (name, (min_val, max_val, is_int)) in enumerate(param_ranges.items()):
        if is_int:
            toolbox.register(f"gene_{i}", random.randint, min_val, max_val)
        else:
            toolbox.register(f"gene_{i}", random.uniform, min_val, max_val)
        genes.append(f"gene_{i}")
    
    def create_individual():
        ind = []
        for gene_name in genes:
            ind.append(getattr(toolbox, gene_name)())
        return creator.Individual(ind)
    
    toolbox.register("individual", create_individual)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    toolbox.register("evaluate", lambda ind: backtest_func(ind, df))
    toolbox.register("mate", tools.cxTwoPoint)
    toolbox.register("mutate", lambda ind: mutate(ind, param_ranges))
    toolbox.register("select", tools.selTournament, tournsize=3)
    
    population = toolbox.population(n=POPULATION_SIZE)
    hof = tools.HallOfFame(3)
    
    stats = tools.Statistics(lambda ind: ind.fitness.values)
    stats.register("max", np.max)
    stats.register("avg", np.mean)
    
    population, _ = algorithms.eaSimple(
        population, toolbox,
        cxpb=CROSSOVER_PROB,
        mutpb=MUTATION_PROB,
        ngen=GENERATIONS,
        stats=stats,
        halloffame=hof,
        verbose=True
    )
    
    return hof[0], hof[0].fitness.values[0]


def mutate(individual, param_ranges):
    """Custom mutation respecting parameter ranges."""
    idx = random.randint(0, len(individual) - 1)
    params_list = list(param_ranges.values())
    min_val, max_val, is_int = params_list[idx]
    
    if is_int:
        individual[idx] = random.randint(int(min_val), int(max_val))
    else:
        individual[idx] = random.uniform(min_val, max_val)
    
    return (individual,)


# ==================== MAIN ====================
def main():
    print("=" * 60)
    print("MULTI-STRATEGY GENETIC ALGORITHM OPTIMIZER")
    print("=" * 60)
    
    df = fetch_data()
    
    results = {}
    
    # Strategy 1: EMA Cross + RSI
    params1 = {
        'ema_fast': (5, 15, True),
        'ema_slow': (15, 40, True),
        'rsi_period': (5, 14, True),
        'rsi_buy': (25, 45, False),
        'rsi_sell': (55, 75, False),
        'take_profit': (0.3, 1.5, False),
        'stop_loss': (0.2, 1.0, False),
    }
    best1, score1 = optimize_strategy("EMA Cross + RSI", backtest_ema_cross_rsi, params1, df)
    results['ema_cross_rsi'] = {
        'params': {
            'ema_fast': int(best1[0]),
            'ema_slow': int(best1[1]),
            'rsi_period': int(best1[2]),
            'rsi_buy': best1[3],
            'rsi_sell': best1[4],
            'take_profit': best1[5],
            'stop_loss': best1[6],
        },
        'fitness': score1
    }
    
    # Strategy 2: VWAP Mean Reversion
    params2 = {
        'rsi_period': (5, 14, True),
        'rsi_buy': (25, 40, False),
        'rsi_sell': (60, 80, False),
        'take_profit': (0.3, 1.5, False),
        'stop_loss': (0.2, 1.0, False),
    }
    best2, score2 = optimize_strategy("VWAP Mean Reversion", backtest_vwap, params2, df)
    results['vwap'] = {
        'params': {
            'rsi_period': int(best2[0]),
            'rsi_buy': best2[1],
            'rsi_sell': best2[2],
            'take_profit': best2[3],
            'stop_loss': best2[4],
        },
        'fitness': score2
    }
    
    # Strategy 3: Bollinger + RSI
    params3 = {
        'bb_length': (15, 30, True),
        'bb_std': (1.5, 2.5, False),
        'rsi_period': (10, 20, True),
        'rsi_buy': (20, 35, False),
        'rsi_sell': (65, 80, False),
        'take_profit': (0.3, 1.5, False),
        'stop_loss': (0.2, 1.0, False),
    }
    best3, score3 = optimize_strategy("Bollinger + RSI", backtest_bollinger_rsi, params3, df)
    results['bollinger_rsi'] = {
        'params': {
            'bb_length': int(best3[0]),
            'bb_std': best3[1],
            'rsi_period': int(best3[2]),
            'rsi_buy': best3[3],
            'rsi_sell': best3[4],
            'take_profit': best3[5],
            'stop_loss': best3[6],
        },
        'fitness': score3
    }
    
    # Final Summary
    print("\n" + "=" * 60)
    print("OPTIMIZATION RESULTS")
    print("=" * 60)
    
    sorted_results = sorted(results.items(), key=lambda x: x[1]['fitness'], reverse=True)
    
    for rank, (name, data) in enumerate(sorted_results, 1):
        print(f"\n#{rank} {name.upper()} (Fitness: {data['fitness']:.2f})")
        print("-" * 40)
        for param, value in data['params'].items():
            if isinstance(value, float):
                print(f"   {param}: {value:.2f}")
            else:
                print(f"   {param}: {value}")
    
    print("\n" + "=" * 60)
    print("🏆 BEST STRATEGY:", sorted_results[0][0].upper())
    print("=" * 60)
    
    return results


if __name__ == "__main__":
    results = main()
