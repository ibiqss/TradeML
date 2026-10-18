# Piyasa hikâyeleri — sonuç (2026-10-18)

Plan: `PLAN_market_story.md` (commit fa60197b, kullanıcı onaylı, sonuçlardan önce). Araçlar `tools/market_story.py` (tercüman), `tools/market_story_test.py`.
Ham: `raw/market_story_selection.json` (önce yalnız seçim açıldı), `raw/market_story_full.json` (son 11 ay sonra bir kez, sekizi birlikte).
İşlem başı net (taker 10 bps/taraf + funding), tam coin notional. **Kabul: 0 / 8.**

| hikâye | seçim n / bps / t | yarılar bps | aynı ay rastgele giriş (bps) | şans p / Holm | son 11 ay n / bps / t | son 3 ay n / bps |
|---|---|---|---|---|---|---|
| L1 sağlıklı devam (long) | 222 / +95 / 1.97 | +41 / +143 | +115 | 0.64 / 1 | 34 / +279 / 2.45 | 18 / +375 |
| L2 kapitülasyon dibi (long) | 6 / −441 | — | — | yetersiz örnek | 1 / −665 | 0 |
| L3 short sıkışması (long) | 68 / +81 / 0.71 | −14 / +210 | −94 | **0.027** / 0.21 | 22 / −123 / −0.98 | 6 / +250 |
| L4 spot'tan gerçek para (long) | 68 / +114 / 1.23 | +52 / +166 | +33 | 0.14 / 0.98 | 18 / +10 | 8 / −47 |
| S1 içi boş yükseliş (short) | 37 / −178 / −1.81 | −240 / −96 | +3 | 0.98 / 1 | 13 / +65 | 1 |
| S2 tepede dağıtım (short) | 0 | — | — | hiç oluşmadı | 0 | 0 |
| S3 geç kalan kaldıraç (short) | 4 / −17 | — | — | yetersiz örnek | 0 | 0 |
| S4 sağlıklı düşüş (short) | 143 / −111 / −1.92 | −150 / −58 | +86 | 1.00 / 1 | 43 / −12 | 2 |

## Okuma
- Long hikâyeleri (L1, L4) para kazanıyor ama aynı ay içinde rastgele açılan long'lar da aynı kadar kazanıyor: kazanç hikâyeden değil, yükselen
  aylarda long olmaktan (beta). L1'in son 11 ayı (+279 bps, t 2.45) güçlü ama seçimde rastgele girişi yenemedi.
- L3 (short'lar birikmiş, fiyat düşmüyor, ilk short kapanışı) tek gerçek zamanlama izi: aynı ay rastgele girişi ~175 bps geçiyor (p 0.027). Ama gürültülü
  (t 0.7), ilk yarı negatif, Holm 0.21 ve son 11 ayda −123 bps → tutmadı.
- Short hikâyeleri (S1, S4) tutarlı negatif: 4 saatlik akışla trend yönünde short açmak, kripto yukarı eğilimine karşı kaybediyor. S1, K2'ye benzese de
  K2'nin OI ve funding z eşikleri, 72 saatlik getiri z'si ve yapısal stopu olmadan çalışmıyor.
- Anlam koşulları çoğaldıkça olaylar seyrekleşiyor: L2 6, S3 4, S2 hiç (4.7 yılda, 3 coin).
REJECTED: bu tanımlarla anlam bağlamlı hikâyeler zamanlama avantajı vermiyor. Tercüman katmanı açıklayıcı araç olarak kalıyor.

# 1 saatlik ölçek — sonuç (2026-10-18)
Plan: `PLAN_market_story_1h.md` (commit bdf98d48). Ham: `raw/market_story_1h_selection.json`, `raw/market_story_1h_full.json`.
1h-A = aynı süre (48 / 24 pencere, tutma 72 s); 1h-B = aynı adım sayısı (12 / 6 saat, tutma 24 s). **Kabul: 0 / 16.**

| varyant / hikâye | seçim n / bps | rastgele girişe göre fazla (bps) / p | son 11 ay n / bps / t | son 3 ay n / bps |
|---|---|---|---|---|
| A L1 sağlıklı devam | 429 / +80 | −26 / 0.83 | 84 / +49 / 0.38 | 42 / +134 |
| A L2 kapitülasyon dibi | 59 / +29 | **+144 / 0.033** | 28 / −231 / −1.62 | 0 |
| A L3 short sıkışması | 373 / +76 | **+56 / 0.050** | 85 / −119 / −1.75 | 21 / +47 |
| A L4 spot'tan gerçek para | 380 / +47 | +22 / 0.24 | 132 / −65 / −1.46 | 40 / −37 |
| A S4 sağlıklı düşüş | 340 / −9 | −61 / 0.95 | 106 / +27 | 6 / −11 |
| B L1 | 513 / +42 | +9 / 0.29 | 86 / −15 | 46 / +38 |
| B L3 | 211 / +23 | +48 / 0.08 | 49 / −31 | 16 / +86 |
| B L4 | 304 / +2 | +7 / 0.37 | 99 / +18 | 33 / +82 |
| B S1 / S4 | 186 / −26 ; 335 / +17 | −29 ; +4 | 52 / −3 ; 94 / +12 | |
| S1/S2/S3 (A), L2/S2/S3 (B) | 4–24 işlem | yetersiz örnek | | |

Okuma: 1 saatte de long hikâyelerinin kazancı rastgele long girişiyle aynı (beta). Rastgeleyi geçen tek iki iz yine dönüş/sıkışma hikâyeleri
(L2 kapitülasyon +144 bps, L3 short sıkışması +56 bps; 4 saatte de L3 +175 bps) ama Holm'u geçmiyorlar ve son 11 ayda üçü de negatif.
Tutarlı tek desen: "sıkışan taraf" hikâyeleri seçimde rastgeleyi yeniyor, forward'da tutmuyor. REJECTED.

# Günlük pencere, haftalık tutma — sonuç (2026-10-18)
Plan: `PLAN_market_story_1d.md` (commit 79a64d70). Ham: `raw/market_story_1d_selection.json`, `raw/market_story_1d_full.json`. **Kabul: 0 / 8.**

| hikâye | seçim n / bps | rastgele girişe göre fazla (bps) / p | son 11 ay n / bps |
|---|---|---|---|
| L1 sağlıklı devam | 95 / −40 | −254 / 1.00 | 13 / −22 |
| L3 short sıkışması | 19 / −415 | yetersiz örnek | 9 / +9 |
| L4 spot'tan gerçek para | 24 / +23 | yetersiz örnek | 4 / +542 |
| S4 sağlıklı düşüş | 51 / +210 | −73 / 0.72 | 15 / +262 |
| L2, S1, S2, S3 | 0–2 | hiç / neredeyse hiç oluşmadı | 0 |

Okuma: günlük ölçekte aynı anlam koşulları çok nadir birlikte oluşuyor (4.7 yıl, 3 coin: 0–95 olay); oluşanlar aynı aydaki rastgele girişi yenemiyor.
Hikâyeler 1 saat, 4 saat ve 1 günde de zamanlama avantajı vermiyor (toplam 0 / 32). Haftalık ölçekte çalışan tek mekanizmalar hâlâ CROWD ve K2C4.
