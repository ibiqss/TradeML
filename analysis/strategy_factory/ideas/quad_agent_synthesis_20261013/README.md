# 4 uzman ajan — sentez (2026-10-13; keşif, kanıt değil)

Ortak kurallar: parametre seçimi yalnız 2022-03 → 2025-10, test 2025-11-01 → 2026-10-11 (son 11 ay) dokunulmadan; plan sonuçtan önce;
10 bps/taraf + funding; BTC/ETH/SOL. Aynı dönemde eşit ağırlık al-tut ≈ −33%, son 3 ay ≈ +37%.

## Son 11 ay sonuçları
| aile | önceden seçilen kural | son 11 ay | son 3 ay | not |
|---|---|---:|---:|---|
| **Pozisyonlanma** | **P1 kalabalığa karşı** (Binance global hesap L/S z 24h ort. > 0.5 → short, < −0.5 → long; günlük, 1/3 özsermaye/coin) | **+46%** (Sharpe 1.17, DD −26.5%) | +0.5% | ızgaranın 6/6'sı pozitif; bağımsız yeniden üretim +44.8%; testte kazanç short tarafından; t 1.07 |
| Pozisyonlanma | P3 sıkışan kalabalık (P1 + 7g fiyat yönü) | +47% (Sharpe 1.21) | −0.9% | |
| Pozisyonlanma | COMBO (5 kural eşit) | +28% (Sharpe 1.19, DD −14%) | +1.3% | en düzgün eğri |
| Akış | F4 büyük vs küçük işlemci (önceden seçilen) | −21% | | rejimde işaret değiştirdi |
| Akış | F6 bileşik akış skoru (seçilmemiş, Sharpe farkı 0.03) | +20% | +4% | kâr BTC short'tan; fiyat trendiyle korelasyon 0.6 |
| Oynaklık | long-only trend, ima edilen vol boyutlu (önceden seçilen) | +3% | +6% | |
| Oynaklık | iki yönlü trend (referans, seçilmemiş) | +32% | +7% | seçim Sharpe'ı 0.62 |
| Yapı | en güçlü long / en zayıf short (önceden seçilen) | −8% | −1% | coinler arası momentum 2023 sonrası çalışmıyor |
| Yapı | SOL/BTC oran çifti | +5% | +5% | |

Önceden seçilen kurallar arasında son 11 ayda gerçekten kazandıran tek kural: **P1 kalabalığa karşı** (ve kardeşleri P3/COMBO).

## Ortak piyasa okuması (veri sonu 2026-10-11)
| | pozisyonlanma | akış | oynaklık | yapı |
|---|---|---|---|---|
| BTC | nötr / hafif ayı (top-trader long azaltıyor, funding −) | nötr / hafif boğa (spot alım, 20g ETF +$1.95B; 5g ETF −$679M) | şok yok, vol sabit | kısa vadede en güçlü coin |
| ETH | **ayı** (kalabalık long z +1.6 düşen fiyata) | nötr / ayı (Coinbase iskontosu, ETF çıkışı) | şok yok | 2 haftalık dibin altında |
| SOL | hafif ayı | hafif ayı (büyük işlemci satışı en güçlü) | şok yok | 2 haftalık dibin altında |
Uzlaşı: kısa vadede ETH ve SOL'de aşağı yönlü eğilim (4 ailenin 3'ü), BTC nötr; orta vadeli toparlanma yapısı henüz bozulmadı.
Canlı kurallar: P1 → ETH short, SOL short, BTC düz; COMBO → üçünde küçük short. Bu bir tahmin veya tavsiye değil; kuralların durumu.

## Uyarılar
- P1'in testteki kazancı short tarafından (seçimde long tarafından): kalabalığın tersi çalışıyor ama kazandıran taraf rejimle değişiyor.
- Son 3 ayda (yükseliş) P1 düz kaldı; test kazancı ağırlıkla 2025-11 ve 2026-06 aylarından.
- 4 ajan toplam ~180 konfigürasyon denedi; aileler arası çoklu test düzeltmesi yok.
- Kalabalık verisi yalnız Binance hesap oranı.

Kaynaklar: `analysis/strategy_factory/ideas/agent_{positioning,flow,vol,structure}_20261013/RESULTS.md`, araçlar `tools/agent_*`.
