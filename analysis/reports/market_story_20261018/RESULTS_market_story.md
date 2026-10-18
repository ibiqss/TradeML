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
