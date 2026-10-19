# Yüksek riskte düşüşü azaltmak: portföy düzeyinde oynaklık hedefleme — ön kayıt (2026-10-19, sonuçlardan önce)

Kullanıcı: "Yüksek risk oranında zararı azaltırsak tadından yenmez." Daha önce başarısız olanlar (tekrar edilmiyor): CROWD üstünde sert stop, düşüş merdiveni,
zaman stopu, K2C4 eşzamanlılık sınırı. Denenmemiş: oynaklığı kayıptan ÖNCE, piyasa çalkantısına göre ayarlamak (sunucudaki B bacağı bunu yalnız CROWD için
yapıyor). Araç `tools/portfolio_dvt.py`. Portföy: CROWD-F1 + K2C4 + TREND_LONG (gerçek ücret, eşit risk ağırlığı seçim döneminden).
Hepsi aynı ortalama riske (seçim dönemi yıllık oynaklık %40) ölçeklenir, böylece getiri farkı değil düşüş farkı ölçülür.

- P0 statik: sabit çarpan (bugünkü yöntem).
- P1 portföy DVT: çarpan_t = clip(hedef / son 60 günün gerçekleşen portföy oynaklığı (en az 30 gün), 0.25, 2), bir gün gecikmeli; sonra ortalama risk %40'a eşitlenir.
- P2 bacak DVT + portföy DVT: her bacak kendi 60 günlük oynaklığıyla ters orantılı ağırlıklandırılır (dinamik risk eşitleme), sonra P1.
Ölçüler (seçim 2022-03 → 2025-10 ve son 11 ay ayrı): maks. DD, Calmar, en kötü ay, en kötü gün, Sharpe, yıllık getiri.
Kabul (P1, P2 ayrı ayrı P0'a göre): iki dönemde de maks. DD en az 2 puan daha sığ VE Sharpe P0'dan en çok 0.05 düşük (ya da yüksek).
