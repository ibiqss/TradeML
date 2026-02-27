---
description: Historik veriyi güncelle ve veri kalitesini doğrula. Gap tespiti, NaN kontrolü, data quality raporu.
---

# /data-update — Veri Güncelleme & Doğrulama Workflow

Historik OHLCV verisini güncellemek ve kalitesini kontrol etmek için kullanılır.

## Ne Zaman Kullanılır
- `/optimize` (Strategy Pipeline) çalıştırmadan önce
- Uzun süredir (>7 gün) veri güncellenmemişse
- Yeni coin/sembol eklemek istediğinde
- Veri bozukluğu şüphesi olduğunda (gap, NaN, anlamsız değerler)

---

## Adım 1: Mevcut Veri Durumunu Kontrol Et

```powershell
python -c "
import pandas as pd, os
symbols = ['SOL', 'BTC']
for sym in symbols:
    p = f'data/historical/{sym}USDT_15m.csv'
    if os.path.exists(p):
        df = pd.read_csv(p, index_col=0, parse_dates=True)
        print(f'{sym}: {len(df):,} bar | {df.index[0]} → {df.index[-1]}')
    else:
        print(f'{sym}: DOSYA YOK')
"
```

**Minimum bar sayısı**: Pipeline için ≥ 6000 bar (~2.5 ay). Backtest için ≥ 2000 bar.

---

## Adım 2: Veriyi Güncelle

Projedeki güncelleme mekanizmasını bul:
```powershell
# Script var mı kontrol et
Get-ChildItem data/ -Recurse -Filter "*.py"
Get-ChildItem deploy/ -Recurse -Filter "*.py" | Select-String "fetch|download|update"
```

Önce projedeki script'i kullan. Script yoksa ccxt ile manuel çek:
```python
import ccxt, pandas as pd
from datetime import datetime, timezone

exchange = ccxt.binanceusdm({"options": {"defaultType": "future"}})
symbol = "SOL/USDT"
timeframe = "15m"
limit = 1000

# Mevcut son bar'dan itibaren çek
df_existing = pd.read_csv("data/historical/SOLUSDT_15m.csv", index_col=0, parse_dates=True)
since = int(df_existing.index[-1].timestamp() * 1000)

ohlcv = exchange.fetch_ohlcv(symbol, timeframe, since=since, limit=limit)
# ... merge ve kaydet
```

**Kural**: Mevcut veriyi üzerine yazmadan önce append-only olduğundan emin ol.

---

## Adım 3: Veri Kalitesi Kontrolleri

```python
import pandas as pd
df = pd.read_csv("data/historical/SOLUSDT_15m.csv", index_col=0, parse_dates=True)

# 1. Eksik mumlar (gap kontrolü)
expected_interval = pd.Timedelta("15min")
time_diffs = df.index.to_series().diff()
gaps = time_diffs[time_diffs > expected_interval * 1.5]
print(f"Gap sayısı: {len(gaps)}")

# 2. NaN kontrolü
print(f"NaN sayısı: {df[['open','high','low','close','volume']].isna().sum().to_dict()}")

# 3. Tutarlılık
bad_hl = (df["high"] < df["low"]).sum()
bad_oc = ((df["open"] > df["high"]) | (df["open"] < df["low"])).sum()
print(f"High<Low: {bad_hl} | Open dışı: {bad_oc}")

# 4. Duplikat
print(f"Duplikat index: {df.index.duplicated().sum()}")

# 5. Sıralama
print(f"Sıralı: {df.index.is_monotonic_increasing}")
```

---

## Adım 4: Data Quality Raporu

```
📊 Veri Kalitesi Raporu — SOLUSDT_15m
=======================================
Bar sayısı:   X,XXX
Tarih aralığı: YYYY-MM-DD → YYYY-MM-DD
Eksik mumlar:  X  (gap > 15dk)
NaN değerler:  X
Duplikat:      X
High<Low:      X
Sıralama:      ✅/❌

Genel Durum: ✅ VERİ TEMİZ / ⚠️ SORUNLAR VAR
```

---

## Adım 5: Sorun Varsa

- **Küçük gap (<1 saat)**: ffill ile doldur
- **Büyük gap**: API'den yeniden çek
- **Duplikat**: `df = df[~df.index.duplicated(keep='last')]`
- **Sırasız**: `df = df.sort_index()`
- **NaN OHLCV**: `df = df.dropna(subset=['open','high','low','close'])`

## Kritik Kurallar
- API key'lerini `.env`'den oku, asla hardcode etme
- `datetime.now(timezone.utc)` kullan — timezone-naive datetime kullanma
- Merge/concat sonrası `reset_index()` veya `sort_index()` çağır
- Pipeline'dan önce mutlaka bu workflow'u çalıştır
