# Bilgi ailesi uyum atlası — önceden sabitlenen kurallar (2026-10-12, sonuç hesaplanmadan)

Keşif seviyesi. Araç: `tools/confluence_atlas.py`. Özellikler `tools/combo_context_study.py` + `tools/cvd_oi_wf.extras`
(bilinme zamanı ızgarası, z = 90 g). Not: C4/K2 sonuçları görüldü; atlas onları da içerir, onları yeniden "keşfetmesi" kanıt sayılmaz.

## Evren ve olaylar
Karar noktaları: 4 saatlik kapanışlar, 2022-03-01 → 2026-10-11, BTC/ETH/SOL. Yalnız trendli bağlam: |TSMOM| ≥ 0.5, d = işaret(TSMOM).
(Yatay bağlam yön tanımsız olduğu için bu atlasın dışında.)
Getiri: 72 saat, giriş karar kapanışı, çıkış +72h kapanış, stop yok. Yön s ∈ {TREND (s = d), KARŞI (s = −d)}.
Net = s·getiri − 20 bps − s·(tutulan sürede funding). Aynı coinde aynı hücrede 72 saat soğuma (olaylar çakışmaz).
t = olay ortalaması / 3 günlük bloklara göre kümelenmiş SE.

## Aileler (trend yönüne göre; x = d · z, eşik ±0.5 → UYUMLU / NÖTR / KARŞI)
F1 fiyat sapması (72h getiri z) · F2 perp agresif akış (perp CVD 72h z) · F3 pozisyonlanma (OI 72h z: ≥ 0.5 BİRİKİM, ≤ −0.5 ÇÖZÜLME;
yönsüz) · F4 kaldıraç maliyeti (funding z) · F5 spot agresif akış (spot CVD 72h z) · F6 ABD spot talebi (Coinbase primi z) ·
F7 türev fiyatlaması (premium index z) · F8 oynaklık (rv7g/rv90g: ≤ 0.8 SIKIŞIK, ≥ 1.25 GENİŞ; yönsüz).

## Hücreler
Seviye 1: 8 aile × 3 durum = 24. Seviye 2: 28 çift × 9 = 252. Seviye 3: 56 üçlü × 27 = 1 512. Her hücre × 2 yön.

## Keşif (yalnız eğitim 2022-03-01 → 2024-07-01)
Hücre ve yön için: eğitim olayı ≥ 40, eğitim net > 0, eğitim t ≥ 2.5 (seviye 1–2) / ≥ 3.0 (seviye 3).
Bir hücre için iki yön de geçerse yalnız yüksek t'li yön.

## Test (2024-07-01 → 2026-10-11, dokunulmadan)
Keşfedilen her hücre: test olayı ≥ 20, test net > 0, tek yönlü test p ile keşfedilenler üzerinde BH q ≤ 0.10 → GEÇTİ.
Rapor: geçen hücreler, hangi ailelerin tekrar ettiği (uyum haritası), keşfedilen ama testte çöken hücreler; ayrıca bilgi için
tüm hücrelerin eğitim/test işaret tutarlılığı (eğitim ve testte aynı işaretli ortalama payı).
