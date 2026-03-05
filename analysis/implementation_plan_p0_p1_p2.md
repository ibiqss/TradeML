# Uygulama Planı (P0/P1/P2) — Kaliteyi Bozmadan Hızlandırma

## P0 (hemen uygulanacak)
1. Pipeline dayanıklılığı
   - `run_state.json` phase checkpoint yazımı
   - `--resume-auto` ile yarım kalan run’ı uygun fazdan devam ettirme
2. Phase-2 hız/kalite dengesi
   - Heuristic pre-ranking
   - `--max-phase2-candidates` ile pahalı backtestleri üst adaylarla sınırlama
3. Parity + no-trade telemetry korunumu
   - mevcut gate/diagnostic yapısı aktif tutulacak

## P1 (yakın vadede)
1. Realized slippage collector
2. Backtest cost model kalibrasyonu (live -> backtest feedback)
3. Deploy gate otomasyonu (promoted + reject reason review)

## P2 (orta vade)
1. Multi-asset adapter katmanı (SOL/ETH execution ayrışması)
2. Portfolio risk policy (symbol cap + total cap + correlation throttle)
3. Realtime diagnostics dashboard

## Hızlandırma Prensibi
- Doğrulama katlarını düşürmeden hızlan:
  - Phase-1/3/4 gate’lerine dokunma
  - Sadece Phase-2’de aday evrenini heuristic + cap ile daralt
- Hız/kalite trade-off kontrollü:
  - Önerilen başlangıç: `--max-phase2-candidates 600-800`
  - Daha hızlı test için: `400-500`
  - Maksimum kalite için: `1000+`
