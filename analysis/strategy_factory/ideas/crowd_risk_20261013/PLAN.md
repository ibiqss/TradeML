# CROWD_MA200 risk kontrolü — plan (2026-10-13, sonuç hesaplanmadan)

Taban: CROWD_MA200 (tools/crowd_forward.py tanımı; günlük 00:00 UTC karar, 24h, ±1/3 / yarım boyut, 10 bps + funding).
Amaç (kullanıcı): kazancı korurken kayıpları ve düşüşleri kontrol altına almak. Araç `tools/crowd_risk.py`. Keşif seviyesi.

## 1. Kayıp teşhisi (betimleyici, 2022-03 → 2026-10)
En kötü 5 düşüş dönemi (başlangıç, dip, toparlanma, derinlik, o dönemde coin/taraf katkısı), en kötü 10 gün ve ay, kayıp serileri
(arka arkaya zararlı gün), coin × taraf × SMA rejimi (aynı / ters) × |z| kovası (0.5–1, 1–1.5, >1.5) × oynaklık rejimi katkıları.

## 2. Risk kontrolleri (ızgara, 24 nokta)
- Boyut: {eşit, ters oynaklık: çarpan = clip(son 365 g medyan 30g-vol / şimdiki 30g-vol, 0.5, 2)}.
- OI filtresi: {yok, karar anında OI 72h z > 0 değilse düz}.
- Stop: {yok, 1.5 × ATR14(günlük), 2.5 × ATR14}; saatlik kapanışla kontrol, tetiklenince o 24 saatin geri kalanı düz.
- Aşırı oynaklık: {yok, 14g vol / 180g medyan > 1.5 ise düz}.
Seçim: 2022-03-01 → 2025-10-31 Calmar (yıllık getiri / |maks DD|), plato (nokta + tek adım komşularının medyanı).
Test: 2025-11-01 → 2026-10-11 dokunulmadan. Raporlanır: toplam, Sharpe, maks DD, Calmar, en kötü ay, en uzun zararlı gün serisi,
son 3 ay; taban ile karşılaştırma; 24 noktanın test dağılımı.
