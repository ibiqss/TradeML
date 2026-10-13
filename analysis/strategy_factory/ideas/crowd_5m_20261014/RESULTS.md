# Kalabalık oranı 5 dakikada — sonuçlar (2026-10-14, keşif, kanıt değil)

Plan: PLAN.md (commit 18efc278). Araç `tools/crowd_5m.py`; ham crowd_5m.json. 12 hücre; "çalışıyor" olan: **0**.
- Brüt kenar her hücrede seçimde pozitif (+3 … +37 bps) ve tutma süresiyle büyüyor (1 s ≈ +3–6, 4 s ≈ +8–14, 12 s ≈ +15–37 bps):
  kalabalığa karşı yön 5 dk ölçekte de doğru, ama küçük.
- Taker maliyetiyle (20 bps) testte tüm hücreler negatif (−2 … −31 bps). Kısa tutmalarda t çok negatif (maliyet baskın).
- Maker (4 bps, dolum modellenmedi): en istikrarlısı 1 günlük z, k = 3, 12 saat tutma: seçim +13.2, test +14.2 bps net; uzun pencereli
  (3 gün) hücreler testte çöküyor.
Okuma: kalabalık kenarı ufukla ölçekleniyor; 5 dk kararlar yalnız daha fazla işlem ve maliyet üretiyor. Doğru ölçek günlük (1–6 gün).
5 dk'nın olası tek kullanımı yürütme: günlük kararın girişini gün içinde limit emirle daha iyi fiyattan almak (ayrı test gerekir).
