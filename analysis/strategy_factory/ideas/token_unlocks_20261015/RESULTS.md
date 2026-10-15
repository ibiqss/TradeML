# Token kilit açılımları — sonuç (2026-10-15)

Plan: PLAN.md (34e49adc). Araç `tools/token_unlocks.py`; ham `token_unlocks.json` (olay listesi dahil). Veri data/snapshots/unlocks_20261015 (manifest sha256).

Ana eşik (yeni açılan ≥ toplam açılmışın %1'i): 170 olay (APT 45, OP 38, ARB 35, SUI 25, LINK 16, AVAX 11), 2022-11 → 2026-10.
| pencere | BTC'ye göre beta-ayarlı kümülatif anormal getiri (bps) | t |
|---|---|---|
| T−10 … T−1 | **−241** | −2.61 |
| T−5 … T−1 | **−193** | −3.24 |
| T … T+5 | −88 | −1.20 |
| T … T+10 | +85 | +0.79 |
İşlem (T−7 kapanışı coin short + β BTC long, T+3 kapanışı kapat, 40 bps): ortalama **+196 bps**, medyan +302, isabet %63.5, **6 coinin 6'sında pozitif**
(APT +122, ARB +272, AVAX +109, LINK +70, OP +221, SUI +305). Kontrol (aynı coin, rastgele gün, aynı işlem): +63 bps → **p 0.117**.
İkincil eşik %0.5: 180 olay, işlem +210 bps, kontrol +48, p 0.062.

Karar (önceden yazılı: olay ≥ 30, net > 0, p ≤ 0.05, ≥ 4/6 coin pozitif): **geçmedi** (p 0.117). Ama bugün test edilenler içinde kalabalıktan bağımsız
en güçlü iz: kilit açılımından önceki 5–10 günde coin BTC'ye göre belirgin geride kalıyor ve açılımdan sonra kısmen toparlıyor. Rastgele günlerin
de +63 bps vermesi bu altcoinlerin dönem boyunca BTC'nin gerisinde kalmasından; olaya özgü fazla ~+130 bps/olay.
Uyarılar: takvimler bugünkü sürüm (geçmişte düzeltilmiş olabilir); aynı günlere denk gelen olaylar bağımsız değil; 6 coin, çoğu 2023+.
Temiz sonraki adım: aynı kuralı hiç bakılmamış başka coinlerde (DefiLlama'da 370 proje) önceden yazılı olarak test etmek.
