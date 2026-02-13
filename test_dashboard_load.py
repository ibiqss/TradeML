
import pandas as pd
import json
from pathlib import Path

def test_load():
    path = Path(r"c:\Users\ibiş\Desktop\TradeBOTU\live_trading\trade_history.json")
    print(f"Reading from: {path}")
    
    if not path.exists():
        print("File does not exist!")
        return
        
    data = json.loads(path.read_text(encoding='utf-8'))
    trades = data.get('trades', [])
    print(f"Total trades in JSON: {len(trades)}")
    
    if not trades:
        print("No trades found.")
        return
        
    df = pd.DataFrame(trades)
    for col in ("entry_time", "exit_time"):
        if col in df.columns:
            print(f"Converting {col}...")
            # print(df[col].head())
            # print(df[col].tail())
            try:
                df[col] = pd.to_datetime(df[col], format='mixed')
            except Exception as e:
                print(f"Error converting {col}: {e}")
                # Try coerce
                df[col] = pd.to_datetime(df[col], errors='coerce')
                print("Coerced errors. NaNs:", df[col].isna().sum())
            
    print("\nDraft DataFrame (tail 5):")
    print(df.tail(5)[['trade_id', 'entry_time', 'pnl_usdt', 'exit_type']])
    
    print("\nWhat Dashboard 'Recent Trades' shows (tail 25 -> sorted):")
    show_cols = ["entry_time", "side", "pnl_pct"]
    view = df[show_cols].tail(25).sort_index(ascending=False)
    print(view.head(5))

if __name__ == "__main__":
    test_load()
