
import re
from datetime import datetime

def analyze_trades():
    try:
        with open('tmux_capture.txt', 'r', encoding='utf-16') as f:
            lines = f.readlines()
            
        print(f"--- Trade Journal (Reconstructed from Logs) ---")
        
        current_time = ""
        current_balance = 0.0
        last_scan = ""
        
        trades = []
        
        for i, line in enumerate(lines):
            line = line.strip()
            # Clean chars
            line = re.sub(r'[^\x20-\x7E]', '', line)
            
            # Track Time & Balance
            # INFO: New Candle: 2026-02-13 06:15:00 | Balance: $44.09
            m_enc = re.search(r'New Candle: ([\d-]+\s[\d:]+) \| Balance: \$([\d\.]+)', line)
            if m_enc:
                current_time = m_enc.group(1)
                new_balance = float(m_enc.group(2))
                if current_balance != 0 and new_balance != current_balance:
                    diff = new_balance - current_balance
                    if abs(diff) > 0.01: # Filter noise
                        print(f"[{current_time}] Balance Change: ${current_balance:.2f} -> ${new_balance:.2f} (PnL: {diff:+.2f})")
                current_balance = new_balance
                
            # Track Indicators
            # INFO: SCAN | $78.6 | T3: UP | ADX: ...
            if "SCAN |" in line:
                last_scan = line
                
            # Detect Trade Entry
            # INFO: Executing SELL | Size: 0.09 | ...
            if "Executing" in line:
                direction = "SHORT" if "SELL" in line else "LONG"
                print(f"\n⚡ TRADE EXECUTION [{current_time}]")
                print(f"   Direction: {direction}")
                print(f"   Log: {line}")
                print(f"   Context (Indicators): {last_scan}")
                print(f"   Balance at Entry: ${current_balance:.2f}")
                trades.append(current_time)

        print(f"\nTotal Trades Found: {len(trades)}")

    except Exception as e:
        print(f"Analysis failed: {e}")

if __name__ == "__main__":
    analyze_trades()
