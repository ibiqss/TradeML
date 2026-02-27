# TradeBOTU — Proje Kuralları

## .agent/workflow okumadan iş yapma
## Projeye bakmadan workflow, GEMINI.md veya README düzenleme

## Proje Bağlamı
Bu proje bir kripto/trading bot ve ML tabanlı analiz sistemidir. Ana pipeline:
1. **Strateji Keşfi**: `ml/strategy_pipeline.py` → 4 aşamalı sistematik pipeline (sinyal screening, combo building, Optuna, walk-forward)
2. **Signal Screening**: `ml/signal_screener.py` → 18+ sinyali tek tek test eder
3. **Combo Building**: `ml/combo_builder.py` → uncorrelated sinyalleri kombine eder
4. **Optuna Fine-tune**: `analysis/parameter_optimizer.py` → SL/TP/trailing/exit parametrelerini optimize eder
5. **Walk-Forward**: `analysis/walk_forward_validator.py` → OOS doğrulama, promoted combo seçimi
6. **Backtest**: `analysis/optimized_backtest.py` → `OptimizedBacktest` → `_external_signals` üzerinden sinyal alır
7. **Sinyal Üretimi**: `ml/indicator_signals.py` → `compute_combo_signals(df, combo)`
8. **Strateji Kayıt**: `analysis/strategy_active.json` → live bot tarafından okunur
9. **Strateji Candidate**: `analysis/strategy_candidate.json` → pipeline çıktısı, aktifleştirmeden önce doğrulanır
10. **Live Bot**: `live_trading/live_botv2.py` → Oracle Cloud'da çalışır (`--live` flag zorunlu)

## Kritik Dosya Yolları
- Historik veri: `data/historical/{SYMBOL}USDT_15m.csv`
- Aktif strateji: `analysis/strategy_active.json`
- Strateji candidate: `analysis/strategy_candidate.json`
- Pipeline çıktıları: `analysis/pipeline_runs/{run_id}/` ve `analysis/pipeline_runs/latest/`
- Live config: `live_trading/core/config.py` → `BotConfig`
- Bot state (Oracle): `~/logs/runtime/bot_state.json`

## Sinyal Birimleri (Kritik!)
- `partial_close_pct` JSON'da **yüzde** formatındadır (örn: `8.0` = %8 margin)
- `indicator_combo.py` bu değeri `/100` ile dönüştürür — JSON'a decimal yazma
- Optimizer yeni parametre üretirse: `PARAM_MAP` (config.py) + `Position` (models.py) + `indicator_combo.py` metadata + `entry_engine.py` + `exit_engine.py` — hepsini güncelle

## Live Bot Mimarisi
```
LiveTradingBot (bot.py) — orchestrator
├── SignalEngine (signal_engine.py) — strateji routing (primary, shadow=disabled)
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
- ~~ml_rules~~ → `ml_shadow_mode = False` (modül kaldırıldı, referans verme)
- ~~indicator_discoverer.py~~ → `ml/strategy_pipeline.py` ile değiştirildi
- ~~discovery_runs/checkpoints~~ → `analysis/pipeline_runs/` kullanılıyor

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

### Warmup Kuralı
- `candle_fetch_limit = 2000` → CVD ve EMA200 convergence için yeterli geçmiş
- `get_analysis_candles(min_bars=2000)` → sinyal üretimi için minimum bar
- Kısa geçmişte CVD sinyali güvenilir değil

### Yeni Exit Parametresi Eklerken Zorunlu Adımlar
1. `Position` dataclass'a yeni alan ekle (`models.py`)
2. `indicator_combo.py` → `analyze()` metadata dict'e ekle (JSON'dan oku, `/100` dönüşüm varsa yap)
3. `entry_engine.py` → Position oluştururken `_replace()` ile yaz
4. `exit_engine.py` → Check fonksiyonunda önce `pos.combo_*` oku, yoksa `self.config.*` kullan
5. `config.py` → `PARAM_MAP`'e ekle (birim dönüşümü gerekiyorsa lambda ekle)

## Veri İşleme Kuralları
- DataFrame işlemlerinde **asla in-place mutation yapma** — her zaman `.copy()` veya yeni DataFrame döndür
- Tarih/saat verilerinde **her zaman timezone-aware** datetime kullan: `datetime.now(timezone.utc)`
- NaN/None değerlerini **açıkça handle et** — `dropna()` veya `fillna()` ile
- Index'leri **daima reset et** (`reset_index()`) merge/concat sonrasında

## Finansal Veri Güvenliği
- API anahtarlarını **asla** kaynak kodda tutma — `.env` dosyası veya environment variables kullan
- `.env` dosyası **daima** `.gitignore`'da olmalı
- API rate limit'lerine uy — retry logic ve exponential backoff kullan

## Backtesting Best Practices
- **Lookahead bias** oluşturmamaya dikkat et — gelecek veriye erişme
- Slippage ve komisyon maliyetlerini **daima hesaba kat**
- Sonuçları **out-of-sample** dönemlerde doğrula
- Parametre optimizasyonunda **overfitting**'e dikkat et — walk-forward zorunlu
- Walk-forward promotion kriterleri: `avg_test_score > 0.05`, `robustness_ratio > 0.40`

## Deploy Kuralları
- Deploy her zaman `deploy/deploy.py` üzerinden yapılır
- Bot başlatma: `python3 live_trading/live_botv2.py --live` (tmux session: `bot`)
- State sıfırlama: `logs/runtime/bot_state.json` → `consecutive_losses: 0`, `pause_until: null`
- Telegram: sadece trade entry/exit/emergency — daily summary LOG only

## Test Kuralları
- Her değişiklikten sonra `python -m pytest tests/ -q --tb=short` çalıştır
- 130 test geçmesi bekleniyor — herhangi bir fail → deploy yapma
- Mock kullanarak API çağrılarını test et — gerçek API'ye bağımlı olma