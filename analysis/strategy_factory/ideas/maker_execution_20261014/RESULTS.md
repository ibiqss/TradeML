# Maliyetin altında kalan etkiler maker emirle — sonuçlar (2026-10-14; görülmüş tarih, betimleyici)

Plan: PLAN.md (commit d76ba4e7). Araç `tools/maker_execution.py`; ham `maker_execution.json`. 31 hücre, BTC/ETH/SOL havuzlanmış, 2022-03 → 2026-10.
T20 senaryosu karar sıklığı çalışmasının net değerlerini 31 hücrenin hepsinde birebir yeniden üretiyor (aynı karar listesi).

## Bulgular
- **Maker dolumu kolay ama ters seçimli.** Dolum oranı %97–99 (60 dk içinde 1 bps geçiş). Dolmayan %1–3 işlem, T12 ile ölçüldüğünde
  ortalama +30 … +350 bps kazanan işlemler; dolanlar ortalamada daha kötü. Yani kaçan işlemler kazananlar.
- **Kısa vadeli etkiler maker ile de zararda.** 4 ve 12 saatlik geri dönüş/akış/OI/oynaklık hücreleri: T20 −15 … −22 → T12 −7 … −14 →
  MAKER işlem başı **−2 … −9 bps** (çoğunda %90 GA sıfırın altında). Ücret tasarrufu (~5–7 bps) brüt avantajı (0 … +4 bps) kurtarmaya yetmiyor.
- 24 saat: crowd_z MAKER +9 bps (GA [−4, +22], ikinci yarı −3), oi_24h +6 (GA [−10, +20]) → uygulanabilir değil.
- 168 saatlik momentum tersine dönüşü: +25 … +48 bps ama GA çok geniş (±130 bps; ~400–470 işlem) ve zaman ölçeği atlasında tahminci yanlılığı gösterilmişti.
- **Ölçütü geçen hücreler (8) yalnız iki özellik, 72 saat ufkunda — ikisi de T20'de zaten kârlıydı:**
  - crowd_z → 72 s (kalabalık konumlanması; CROWD ile aynı bilgi): MAKER işlem başı +47 … +50 bps, GA ≈ [+14, +85]; ilk yarı +85, ikinci yarı +13.
  - flow_24h → 72 s (24 saatlik taker akış oranı yönünde): +45 … +50 bps, GA ≈ [+3, +88]; ilk yarı +54 … +64, ikinci yarı +37.
    Karar sıklığı çalışmasında BH q = 0.124 ile sınırda elenmişti; IC yarılarda 0.070 → 0.029 zayıflıyor; agent_flow_20261013'te akış ailesi
    kurallarının çoğu testte kaybetmişti. Görülmüş tarihte, çok hücre arasından → keşif adayı, kanıt değil.

## Okuma
Maliyet modelini değiştirmek kısa vadeli etkileri kâra çevirmiyor: sorun maliyet değil, etkinin brüt büyüklüğü (işlem başı birkaç bps).
Maker yürütme zaten kârlı olan 72 saatlik etkilere işlem başı ~5–10 bps ekliyor. Binance perp'te bu kamu verisiyle kısa vadeli yönsel
araştırma burada kapatılabilir; geriye kalan tek yeni iz flow_24h → 72 s (forward'da izlenmeden aday sayılmaz).
