# Plan — çift göreli değer (2026-11-11; sonuçlardan önce yazıldı)

**Soru.** İki coinin oranında, piyasa yönünden bağımsız, maliyet sonrası pozitif bir getiri var mı?

**Mekanizma.**
- PAIR_REVERT: oran kısa vadede aşırı açılınca (bir coine geçici akış, likidasyon) geri döner. Karşı taraf: aşırı tek yönlü akış.
- PAIR_TREND: oran bilgi yavaş yayıldığı için kendi yönünde devam eder (göreli momentum).

**Görülen / farklı olan.** Haftalık 23 coinlik piyasa-nötr kesit (funding taşıma ve kaldıraç birikimi) 0/2 ve borsalar arası funding farkı denendi. Çift oranı üzerinde kural hiç çalıştırılmadı. Son 11 ay bağımsız değildir; kanıtın temiz kısmı alt/BTC çiftlerindedir.

## Çiftler (A / B, A long ve B short = oran long)
- Çekirdek: ETH/BTC, SOL/BTC, SOL/ETH.
- Alt: AVAX, LTC, DOT, NEAR, BCH, TRX, ATOM, ETC, XRP, BNB, DOGE, ADA, LINK — her biri /BTC (13 çift).

## Tanımlar (00:00 UTC, karar anında bilinir)
lr = ln(A / B) günlük kapanış. z = (lr − 30 g ortalama) / 30 g std. Oran getirisi σ: lr farkının 30 g std'si.

| kural | giriş | çıkış | yön |
|---|---|---|---|
| PAIR_REVERT | \|z\| ≥ 2 | z sıfırı geçince ya da 10. gün sonunda | z ≥ 2 oran short, z ≤ −2 oran long |
| PAIR_TREND | \|lr − lr[−30]\| / (σ·√30) ≥ 1 | 7 gün sonra | oran yönünde |

Çift başına tek pozisyon. Boyut girişte min(0.20 / yıllık oran σ, 2); bacaklar eşit dolar (A +w/2, B −w/2). Portföyde çiftlere eşit ağırlık; aynı coindeki bacaklar netlenir.

## Maliyet
Taker, taraf başı 5 bps; işlem bazlı netinde iki bacak giriş + çıkış = 20 bps. Stres: taraf başı 10 bps. İşlem bazlı hesapta funding yok; günlük portföyde var.

## Karar (önceden sabit, 16 çift havuzu)
**PAPER-İZLEME**, hepsi birden:
1. En az 30 işlem.
2. Ortalama net > 0; haftalık kümelenmiş tek yönlü p ≤ 0.10 ve iki kuralın ailesinde BH q ≤ 0.20.
3. Aynı çift / ay / yön ve aynı tutma süresiyle rastgele giriş kontrolü p ≤ 0.10.
4. half1, half2, test ortalama netleri ≥ 0.
5. Maliyet stresinde ortalama net > 0.
6. Çekirdek ve alt çift ortalamaları ayrı ayrı ≥ 0.

Aksi RED. Geçen kural için günlük portföyün F1 ve TREND_LONG korelasyonu, piyasa betası, çarpıklık ve `research_core.contribution` raporlanır. Kurallar ve eşikler sonuçtan sonra değiştirilmez.

Araç `tools/pair_rv.py`, testler `tests/test_pair_rv.py`.
