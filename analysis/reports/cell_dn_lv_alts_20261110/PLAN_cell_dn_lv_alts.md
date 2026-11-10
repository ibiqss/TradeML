# Plan — CELL_DN_LV, bakılmamış coinlerde aynen (2026-11-10; sonuçlardan önce yazıldı)

**Soru.** BTC/ETH/SOL'de 27 işlemle görülen CELL_DN_LV kuralı, hiç değiştirilmeden başka coinlerde de çalışıyor mu?

**Kural (değişmez, `tools/regime_cell_rules.cell_dn_lv`).** BTC rejimi DOWN/LOVOL (BTC `tsmom` ≤ −0.5 ve BTC `rv7_rv90` yüzdeliği < 0.5) iken, coinin `oi_72h_z` değeri kendi önceki 365 gününün yüzdeliğinde ≥ 0.80 ve `funding_z` > 0 ise short, 00:00 UTC kararı, 72 saat tutma, coin başına tek pozisyon.

**Evren.** AVAX, LTC, DOT, NEAR, BCH, TRX, ATOM, ETC, XRP, BNB, DOGE, ADA, LINK (13 coin). Bu kural bu coinlerde hiç çalıştırılmadı; coinlerin kendisi başka çalışmalarda kullanıldı. Altlar BTC rejimine bağlı olduğundan aynı günlerde birlikte tetiklenebilirler: bağımsız işlem sayısı ham sayıdan küçüktür, istatistik haftalık kümelenmiş hesaplanır.

**Maliyet.** Bu coinlerde limit emir dolum verisi yok: giriş ve çıkış taker, taraf başı 5 bps (REAL_USDT_BNB `taker_side`). Stres: taraf başı 10 bps. İşlem bazlı hesapta funding yok (short pozitif funding'de funding alır; ihmal etmek sonucu kötüleştirir). Günlük portföy hesabında funding var.

**Dönem.** 2022-03 → 2026-10-14; half1 < 2024-01, half2 < 2025-11, test ≥ 2025-11.

## Ölçümler
Aracı `tools/cell_dn_lv_alts.py`, testler `tests/test_cell_dn_lv_alts.py`.
- İşlem bazlı net (brüt − 10 bps): ortalama, kazanma, en iyi 5 / 10 işlem çıkınca, coin ve yıl dağılımı.
- Haftalık kümelenmiş t (7 günlük takvim blokları), tek yönlü p.
- Aynı coin / ay / yön rastgele giriş (2000 çekiliş): ortalama net ve p.
- Günlük portföy (coin başına 1/13 ağırlık, `ce.coin_book` taker 5 bps, funding dahil): Sharpe, dönemler, DD; F1 ve TREND_LONG ile korelasyon ve `research_core.contribution`.
- Referans: aynı ölçümler BTC/ETH/SOL için.

## Karar (önceden sabit)
**DOĞRULANDI**, hepsi birden:
1. En az 30 işlem.
2. Ortalama net > 0 ve haftalık kümelenmiş tek yönlü p ≤ 0.10.
3. Rastgele giriş kontrolü p ≤ 0.10.
4. half1, half2, test ortalama netleri ≥ 0.
5. Maliyet stresinde (10 bps / taraf) ortalama net > 0.

Aksi **DOĞRULANMADI**. DOĞRULANDI olursa CELL_DN_LV paper bacağı adayı olur (BTC/ETH/SOL ve alt sepet ayrı kayıtlar); sunucu değişikliği kullanıcı onayı ister, Ocak planına girmez. Sonuç ne olursa olsun kural ve eşikler değiştirilmez.
