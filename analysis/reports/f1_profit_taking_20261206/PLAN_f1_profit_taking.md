# CROWD-F1 / G / H Kâr Alma ve Kâr-Koruma Çıkışları Çalışması — Ön Kayıt (2026-12-06)

## Amaç
573 epizodun (`2022-03 → 2026-10-14`) saatlik MFE röntgeni, `CROWD-F1`'in gördüğü tepe kârın (`+%4,501`) **`%79`'unu (`-%3,551`)** geri verdiğini ve `+%5` kâr gören her 4 işlemden 1'inin (`61/238`, `SOL`'da `31/93`) zararla kapandığını gösterdi. Geçmiş çıkış çalışmaları yalnızca zarar stoplarını (`-3%..-12%`, girişten itibaren `3σ/4σ` Chandelier) ve gösterge bozulmalarını test etti; **yalnızca kâr görünce çalışan çıkış mekanizmaları** hiç gerçek günlük MTM + gerçek funding ile test edilmedi.

Bu çalışmada 3 temiz kâr-alma ailesi (6 sabit varyant, parametre taraması yok) gerçek saatlik OHLC + gerçek funding + günlük MTM muhasebesiyle `F1`, `G`, `H`, tek-coin `SOL`, `13` altcoin ve hiç dokunulmamış **53 günlük sunucu forward'ı (`2026-10-14 → 2026-12-05`)** üzerinde sınanır.

**Veri & Dürüstlük Notu (`DATA_SEEN / posthoc: true`):** `2022-03 → 2026-10-14` verisi daha önce görülmüştür. Geçen varyantlar doğrudan canlıya alınmaz; yalnızca paralel `PAPER-İZLEME` adayı olur. Gerçek dışı-örnek kontrolü `13` altcoin ve `53` günlük sunucu forward'ıdır.

## Taban & Yürütme Sözleşmesi (Gerçek Günlük MTM + Gerçek Funding)
- **Veri:** `refresh_20261014/historical/{BTC,ETH,SOL}USDT_1h.parquet` (tam saatlik OHLC) + `L.fr[s]["funding"]` (gerçek saatlik funding) + `13` altcoin (`ALTS`) saatlik OHLC ve funding.
- **Maliyet (`REAL_USDT_BNB` + muhafazakâr stop kayması):**
  - Normal `00:00 UTC` yeniden dengeleme ve limit TP dolumu: `maker = 1.8 bps` (`0.00018`), ayrıca `taker` stres kontrolü (`5.0 bps`).
  - Stop / BE / iz süren çıkış dolumu: gap-duyarlı (`open` seviyenin ötesindeyse `open`'dan, aksi halde stop seviyesinden) + `taker 5.0 bps + stop_slip 10.0 bps = 15.0 bps` toplam çıkış maliyeti.
- **Kesin nedensellik (bar içi iyimserlik sıfır):**
  - Limit TP hedefi giriş fiyatından önceden borsada bekler (`high >= tp` veya `low <= tp`).
  - BE stop ve kâr-sonrası iz süren stop yalnızca **kapanmış saatlik bar** (`close`) eşiği geçtikten sonra **bir sonraki saatlik barlardan itibaren** devreye girer; aynı barda hem tetiklenip hem kâr kilitlemez.
  - Epizot içinde tam çıkış (`TP` veya `trail` / `BE`) gerçekleşince pozisyon `0` olur ve o epizot bitene kadar (sinyal `0`'a dönene veya yön değiştirene kadar) yeniden girilmez.
- **Parite:** Çıkış kapalıyken (`NONE`) saatlik MTM motoru `chandelier_f1_nl_study.simulate_f1_coin_chandelier(..., None)` ile `0.0` farkla eşleşir ve `research_core.crowd(0.75)` ile yıllık/dönemsel paritesi raporlanır.

## Ön-Kayıtlı 6 Sabit Varyant (3 Aile)

### Aile A — Sabit Limit TP (kârı al, o epizotta bekle)
1. **`TP_12`:** Epizot giriş fiyatından `+%12` kârda limit TP ile %100 kapat, epizot bitene kadar düz kal.
2. **`TP_15`:** Epizot giriş fiyatından `+%15` kârda limit TP ile %100 kapat, epizot bitene kadar düz kal.

### Aile B — Yarı TP + Breakeven Stop (kârın yarısını kilitle, kalan yarısıyla büyük trendi sür)
3. **`PARTIAL_10_BE`:** Girişten `+%10` kârda pozisyonun `%50`'sini limit TP ile kapat; o bar kapandıktan sonraki saatlerden itibaren kalan `%50`'ye giriş `+0.2%` seviyesinde BE stop koy (kalan yarı epizot sonuna veya BE stopa kadar taşınır).
4. **`PARTIAL_12_BE`:** Aynı kural, kısmi TP eşiği `+%12`.

### Aile C — Kâr-Sonrası İz Süren Stop (yalnızca kâr görünce devreye girer)
5. **`PTRAIL_12_6`:** Kapanmış saatlik kâr `+%12`'ye ulaşınca sonraki saatlerden itibaren kapanış tepesinden `%6` geride iz süren stop çalıştır (yalnızca sıkılaşır, gevşemez).
6. **`PTRAIL_15_7`:** Kapanmış saatlik kâr `+%15`'e ulaşınca sonraki saatlerden itibaren kapanış tepesinden `%7` geride iz süren stop çalıştır.

## Ölçülecek Metrikler ve Kabul Kapıları
- **Standart protokol kapıları (`PAPER-İZLEME`, aksi halde `RED`):**
  1. Birim testleri (`0.0` parite, nedensellik kesme testi, gap/BE bar sırası testi).
  2. Taban `F1`'e karşı eşleştirilmiş blok-bootstrap `P(gain <= 0) <= 0.10` ve aile içi BH `q <= 0.20`.
  3. `half1`, `half2`, `test` dönemlerinin üçünde de `ΔSharpe >= 0`.
  4. Eşit-volatilite MaxDD tabandan en fazla `3.0` puan derin; taker stresinde `ΔSharpe_taker > 0`; en iyi 5 fark günü hariç `ΔSharpe > 0`.
- **Kullanıcı fayda / kâr-koruma karnesi (ayrıca raporlanır — Sharpe geçmese bile gerçek faturayı görmek için):**
  - `F1`, `G`, `H` ve yalnız `SOL` üzerinde toplam getiri `%`, CAGR `%`, MaxDD `%`, en uzun su altı (gün), pozitif ay `%`, isabet `%`, `+%10` görüp zararla biten işlem sayısı, ortalama geri verme (puan), `13` altcoin transfer oranı ve **53 günlük sunucu forward'ı (`2026-10-14 → 2026-12-05`)**.
