# newdata2 kaynakları tek başına bacak olarak — ön kayıt (2026-11-25, bu kurallar koşulmadan)

Neden: [envanter düzeltmesi](../data_sources_20261125/INVENTORY.md). Bu 9 değişken yalnız F1 / CROWD **boyut çarpanı** olarak denendi
([RESULTS_newdata2_sizing.md](../crowd_risk_20261015/RESULTS_newdata2_sizing.md)). Kendi pozisyonunu açan bir bacak olarak hiç denenmedi.
**Kısmi veri görüldü:** değişkenlerin CROWD getirisiyle ilişkisi biliniyor, kendi başına yön getirisi bilinmiyor. Defterde bayrak
`PARTIAL_DATA_SEEN`. Değişkenler aynı kodla kurulur (`crowd_newdata2.variables`, bilinme zamanları aynı: CFTC rapor salısı + 4 gün,
zincir üstü D + 1, Hyperliquid / COIN-M saatlik ve 00:00'da bilinen), 90 günlük z.

## Kural (hepsi aynı)
BTC, ETH, SOL; coin başı 1/3. Günlük 00:00 UTC kararı: z ≥ +e → yön, z ≤ −e → ters yön, arada pozisyon yok. Ertesi gün yeniden.
Birincil eşik **e = 1.0**; plato için e ∈ {0.5, 1.0, 1.5}. Motor `crowd_economics.coin_book` (taker 5 bps / taraf, gerçek funding, pozisyon
değişimi bir saat sonra). Dönem 2022-03-01 → 2026-10-14 (veri sonra başlıyorsa veri başı: Hyperliquid 2023-05).

## Yön (mekanizmadan, tek; sonuçlardan önce sabit)
| değişken | yön | gerekçe |
|---|---|---|
| CFTC_AM (varlık yöneticisi net payı) | TAKİP | gerçek para talebi |
| CFTC_LEV (kaldıraçlı fon net payı) | KARŞIT | kaldıraçlı spekülatif kalabalık |
| HL_FUND (Hyperliquid 24 s funding z) | KARŞIT | kalabalık long ödüyor (F1 mekanizması, başka borsa) |
| HL_SPREAD (HL − Binance funding z) | KARŞIT | HL kalabalığı Binance'ten daha long |
| OC_FEES, OC_TX, OC_ADDR (BTC zincir üstü) | TAKİP | ağ kullanımı / talep artışı (üç coine piyasa seviyesi) |
| CM_OI (COIN-M OI 72 s değişim z) | KARŞIT | coin teminatlı kaldıraç birikimi |
| CM_TAKER (COIN-M taker al/sat 24 s z) | TAKİP | agresif alım akışı devam eder |

## Kapılar (her değişken, birincil e = 1.0; hepsi → PAPER-İZLEME, sıfır ağırlık)
1. `research_eval.Ctx.evaluate_series` RED değil; q = 9 değişken üzerinde BH.
2. Plato: e ∈ {0.5, 1.0, 1.5} seçim Sharpe'larının medyanı > 0 ve üçü de aynı işaret.
3. 2 × maliyetle seçim Sharpe'ı > 0.
4. |korelasyon| F1 ile ≤ 0.3.
5. 2024-01-01 → 2026-10-14 Sharpe'ı > 0.
Betimleyici: yıllık Sharpe, pozisyonda gün payı, `rc.contribution`.

## Çıktı
`tools/newdata2_standalone.py` + `tests/test_newdata2_standalone.py`. `RESULTS_newdata2_standalone.md`, `raw/newdata2_standalone.json`,
`raw/daily.parquet`. Defter: `ND2_<değişken>_E1` (posthoc değil, `PARTIAL_DATA_SEEN`).
