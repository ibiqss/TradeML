# Plan — büyük yönlü hareketler: F1'den bağımsız yeni strateji (2026-11-09; sonuçlardan önce yazıldı)

**Soru.** BTC / ETH / SOL'de büyük yönlü hareketlerden önce hangi koşullar var; bu koşullar önceden biliniyor mu, yönü söylüyor mu, aynı koşullar hareketsiz ya da ters biten durumlarda ne sıklıkla görülüyor?

**Bağımsızlık.** Girdilerde perakende kalabalık oranı ve üst hesap oranı yok (`z24`, `count_long_short_ratio`, `toptrader_z` kullanılmaz). F1 yalnız sonda portföy katkısı satırında geçer.

**Veri görüldü.** Son 11 ay 54'ten fazla planda kullanıldı, bağımsız doğrulama değildir. Bu yüzden en iyi sonuç PAPER-İZLEME olabilir, KABUL verilmez.

**Envanter.** Kapanan aileler tekrar edilmez: market story (0/32), liquidity sweep, gamma, forced flow, likidasyon, opsiyon akışı, K2/C4. `tools/compression_breakout.py` (2026-10-13) ızgara aramalı, trend takipli bir denemeydi (seçimde +%59, son 11 ay düz). Burada ızgara yok, tek sabit kural var.

Araç `tools/big_move_study.py`, testler `tests/test_big_move_study.py`. Dönemler ve maliyet `research_core`: 2022-03 → 2026-10-14, REAL_USDT_BNB. Parametre aramak yok; aşağıdaki sayılar sabittir.

## Tanımlar (karar 00:00 UTC, coin başına)
- σ: günlük getirinin önceki 30 gün std'si (en az 20).
- Ufuk 72 s. norm = ln(c[t+72 s] / c[t]) / (σ·√3).
- **BÜYÜK**: |norm| ≥ 1.5. Yukarı / aşağı norm işaretinden.
- P(x): x'in kendi önceki 365 günündeki yüzdelik sırası (en az 120 gün, o günün değeri geçmişe katılmaz).

## Aşama 1 — koşul taraması (betimleyici)
8 özellik: `rv7_rv90`, `oi_72h_z`, `funding_z`, `volume_z`, `taker_buy_24h`, 30 gün aralık konumu, 72 s getiri / (σ·√3), |24 s getiri| / σ. Her biri için iki koşul: P ≤ 0.20 ve P ≥ 0.80. Toplam 16 koşul.

Her koşul için:
- **Hareket:** P(BÜYÜK | koşul) − P(BÜYÜK | koşul yok).
- **Yön:** büyük hareketlerde yukarı payı, koşul var − koşul yok. Piyasanın genel yönü böylece çıkarılır.
- Başarısızlık: koşul varken hareketsiz, yukarı, aşağı biten payları.
- Üç coinin satırları havuzlanır. Takvim ayı blok bootstrap (2000 çekiliş), iki yönlü p. Hareket ve yön ayrı ailelerde BH.

**Yön kapısı:** q ≤ 0.20, fark half1 / half2 / test'te aynı işaretli, koşul altında en az 30 büyük hareket. Kapıyı geçen koşul sonradan seçilmiş sayılır: `POST-HOC` etiketiyle aynı işlem kuralına girer, kendi ailesinde BH ve aynı ay rastgele giriş kontrolü (tek yönlü olduğu için zorunlu) uygulanır.

## Aşama 2 — önceden sabit 4 kural
Hepsi iki yönlü. Giriş 00:00 kararı, 72 s tutma, coin başına tek pozisyon (tutarken yeni giriş yok), boyut girişte min(0.20 / yıllık σ, 2), coin ağırlığı 1/3.

| kural | mekanizma | koşul | yön |
|---|---|---|---|
| COIL_BREAK | oynaklık sıkışınca birikmiş emirler kırılımla boşalır | son 5 günde P(`rv7_rv90`) ≤ 0.20 ve kapanış önceki 20 günün dışında | kırılım yönü |
| LEVER_COIL | fiyat yerindeyken kaldıraç birikir, pahalı taraf tasfiye olur | P(`oi_72h_z`) ≥ 0.80 ve \|72 s getiri\| / (σ·√3) ≤ 0.5 | −işaret(`funding_z`) |
| RANGE_PRESS | dar oynaklıkta aralık kenarına yaslanan fiyat kenarı kırar | P(`rv7_rv90`) ≤ 0.20 ve aralık konumu ≥ 0.8 / ≤ 0.2 | kenar yönü (üst long, alt short) |
| IMPULSE | hacimli şok, bilgi yavaş yayıldığı için devam eder | \|24 s getiri\| / σ ≥ 2 ve P(`volume_z`) ≥ 0.80 | şok yönü |

## Karar (docs/RESEARCH_PROTOCOL.md 2026-10-23, tek başına sinyal)
**PAPER-İZLEME** için hepsi:
1. Tüm dönem günlük net ortalaması için ay blok bootstrap ile P(ortalama ≤ 0) ≤ 0.10.
2. Dört kuralın ailesinde BH q ≤ 0.20.
3. half1, half2, test toplam netleri ≥ 0.
4. En az 30 işlem.
5. POST-HOC ya da işlemlerinin %80'inden fazlası tek yönde olan kural için: aynı coin / aynı ay / aynı yön rastgele giriş kontrolü p ≤ 0.10 (300 çekiliş).

Kalanı RED. Rastgele kontrol iki yönlü kurallarda da bilgi amaçlı raporlanır. Taker maliyetiyle sonuç ayrıca raporlanır (`ce.coin_book` taker).

Her kural için `research_core.contribution` raporlanır: CROWD_F1, K2C4, TREND_LONG ile korelasyon ve eklemenin Sharpe etkisi. Katkı raporu kararı tek başına değiştirmez; RED olan kuralın katkısı belirgin pozitifse sonuçlar bölümünde ayrıca yazılır, ayrı plan gerektirir.

Geçen kural Ocak planına girmez; sabit kuralla ayrı paper bacağı önerilir, sunucu değişikliği kullanıcı onayı ister.
