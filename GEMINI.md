# TradeBOTU — Proje Kuralları

## .agent/workflow okumadan iş yapma

## Proje Bağlamı
Bu proje bir kripto/trading bot ve ML tabanlı analiz sistemidir. Ana pipeline:
1. **GA Keşfi**: `ml/indicator_discoverer.py` → `IndicatorDiscoverer` GA ile en iyi `IndicatorCombo` bulur
2. **Optuna Fine-tune**: `analysis/parameter_optimizer.py` → SL/TP/trailing parametreleri optimize
3. **Walk-Forward**: `analysis/walk_forward_validator.py` → OOS doğrulama
4. **Backtest**: `analysis/optimized_backtest.py` → `OptimizedBacktest` → `_external_signals` üzerinden sinyal alır
5. **Sinyal Üretimi**: `ml/indicator_discoverer.py` → `compute_combo_signals(df, combo)` 
6. **Strateji Kayıt**: `analysis/strategy_active.json` → live bot tarafından okunur
7. **Live Bot**: `live_trading/live_botv2.py` → Oracle Cloud'da çalışır (`--live` flag zorunlu)
8. **ML Analizi**: `ml/indicator_analyzer.py` → hangi indikatörlerin daha iyi olduğunu analiz eder

## Kritik Dosya Yolları
- Historik veri: `data/historical/{SYMBOL}USDT_15m.csv`
- Aktif strateji: `analysis/strategy_active.json`
- GA checkpoint: `analysis/discovery_runs/checkpoints/latest.json`
- GA sonuçları: `analysis/discovery_runs/results/`
- İndikatör analizi: `analysis/indicator_analysis.json`
- Live config: `live_trading/core/config.py` → `BotConfig`
- Bot state (Oracle): `~/logs/runtime/bot_state.json`

## Live Bot Mimarisi
```
LiveTradingBot (bot.py) — orchestrator
├── SignalEngine (signal_engine.py) — strateji routing (primary + shadow)
├── EntryEngine (entry_engine.py) — pre-entry checks + execution
├── ExitEngine (exit_engine.py) — SL/TP/trailing/partial/stale/retrace/reversal
├── RiskEngine (risk_engine.py) — position sizing + drawdown + loss streak
├── OrderExecutor (order_executor.py) — 3x market retry, 2x SL/TP retry
├── DataFetcher (data_fetcher.py) — REST + WS (24h auto-reconnect)
├── PositionManager (position.py) — immutable Position tracking
└── Models (models.py) — frozen dataclasses
```

### Kaldırılan Özellikler (dead code temizlendi)
- ~~breakeven~~ → trailing stop bu işi yapıyor
- ~~early_exit~~ → stale exit yeterli
- ~~profit_protection~~ → trailing + partial close yeterli

### Order Execution Güvenlik
- Market orders: **3x retry** + exponential backoff
- SL/TP orders: **2x retry** + non-retryable error classification
- Emergency: SL fail + close fail → **Telegram CRITICAL alert**
- Trailing: **place-before-cancel** (pozisyon asla SL'siz kalmaz)
- Exchange close → **PnL kaydedilir** (drawdown tracking doğru kalır)

### Position Sizing (Backtest Paritesi)
```
size = risk_amount / sl_distance   (leverage bölmesi YOK!)
```

## Veri İşleme Kuralları
- DataFrame işlemlerinde **asla in-place mutation yapma** — her zaman `.copy()` veya yeni DataFrame döndür
- Büyük veri setlerinde **chunked processing** kullan, tüm veriyi belleğe yükleme
- Tarih/saat verilerinde **her zaman timezone-aware** datetime kullan
- NaN/None değerlerini **açıkça handle et** — `dropna()` veya `fillna()` ile
- Index'leri **daima reset et** (`reset_index()`) merge/concat sonrasında

## Finansal Veri Güvenliği
- API anahtarlarını **asla** kaynak kodda tutma — `.env` dosyası veya environment variables kullan
- `.env` dosyası **daima** `.gitignore`'da olmalı
- API rate limit'lerine uy — retry logic ve exponential backoff kullan
- Finansal hesaplamalarda **Decimal** tipi kullan, float precision hatalarından kaçın

## Backtesting Best Practices
- **Lookahead bias** oluşturmamaya dikkat et — gelecek veriye erişme
- Slippage ve komisyon maliyetlerini **daima hesaba kat**
- Sonuçları **out-of-sample** dönemlerde doğrula
- Backtest warmup: `start_idx = min(200, n_bars//3)` — EMA200 converge için
- Parametre optimizasyonunda **overfitting**'e dikkat et

## GA & ML Pipeline Kuralları
- GA sonuçlarını `analysis/discovery_runs/results/` altına kaydet (kök dizine değil)
- Her generation checkpoint: `discovery_runs/checkpoints/{run_id}.json` + `latest.json`
- `_external_signals` yolu kullan — `_strategy_rules` / `rule_signal.py` kaldırıldı
- `IndicatorDiscoverer` gate kriterleri: Sharpe ≥ 1.2, MaxDD ≤ 12%, PF ≥ 1.25

## Deploy Kuralları
- Oracle Cloud: `scp live_trading/ + analysis/strategy_active.json`
- Bot başlatma: `python3 live_trading/live_botv2.py --live` (tmux session: `bot`)
- State sıfırlama: `logs/runtime/bot_state.json` → `consecutive_losses: 0`
- Telegram: sadece trade entry/exit/emergency — daily summary LOG only

## Test Kuralları
- Backtest sonuçlarını **bilinen veri setleriyle** karşılaştır
- Edge case'leri test et: boş veri, tek satır, NaN dolu sütunlar
- Mock kullanarak API çağrılarını test et — gerçek API'ye bağımlı olma
- Oluşturulan test scriptlerini işleri bitince sil