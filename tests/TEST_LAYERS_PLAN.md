# Test Layers Plan (Phase 4 Kickoff)

## Hedef
Testleri 3 katmana ayırmak:
- unit
- integration
- e2e

## Geçiş Stratejisi
1. Mevcut test dosyalarını işaretle (marker veya isim standardı)
2. CI komutlarını katman bazlı çalıştır
3. Pipeline smoke testi ekle

## İlk aday sınıflandırma
- unit: `test_indicator_signals.py`, `test_risk_and_config.py`
- integration: `test_strategy_pipeline.py`, `test_live_core.py`, `test_integration.py`
- e2e: canlıya yakın dry-run akış testleri (eklenecek)

## Not
Dosya taşımadan önce marker yaklaşımıyla başlanmalı (risk düşük).