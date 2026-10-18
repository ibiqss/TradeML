# Zorunlu akışlar — sonuç (2026-10-18)

Plan: `PLAN_forced_flow.md` (commit e05d940c). Araçlar `tools/deribit_expiry_delta.py`, `tools/forced_flow.py`; ham `raw/forced_flow.json`;
vade deltası serisi `analysis/strategy_factory/ideas/forced_flow_20261018/`. Pencere işlemleri maker 2 bps/taraf. **İşlem kabulü: 0 / 3.**

## Z1 — opsiyon vadesinde hedge kapatma
Vadesi gelen opsiyonlarda piyasa yapıcı deltası ortanca BTC 4.4 M $ (cuma 24.7 M $), ETH 2.0 M $ (cuma 14.1 M $).
| | uzlaşma penceresi 07→08 c (t), seçim / 11 ay | sonrası 08→12 | cuma | işlem (|z| ≥ 1) seçim maker bps (t) / 11 ay |
|---|---|---|---|---|
| BTC | +0.023 (0.76) / −0.004 (−0.21) | −0.019 (−0.43) | +0.019 (0.63) | +1.1 (0.3) / −2.8 |
| ETH | −0.018 (−0.48) / +0.176 (1.15) | −0.012 (−0.29) | −0.022 (−0.63) | +3.4 (0.4) / −1.6 |
Mekanizma yok: hedge kapatma fiyatta görünmüyor (piyasa yapıcılar büyük ihtimalle hedge'i vadeden önce kademeli kapatıyor).

## Z2 — ETF uzlaşma penceresi (15:00–16:00 New York)
| | pencere c (t) seçim / 11 ay | plasebo sırası | pencere sonrası 16→18 NY c (t) seçim / 11 ay | pencere işlemi maker bps (t) seçim / 11 ay |
|---|---|---|---|---|
| BTC | +0.013 (1.09) / +0.030 (2.11) | %74 | **−0.050 (−3.99)** / −0.007 (−0.45) | −3.2 (−0.7) / +9.2 (1.5) |
| ETH | −0.030 (−0.88) / +0.090 (1.95) | %22 | −0.084 (−1.53) / +0.056 (0.60) | +3.8 (0.5) / +17.5 (2.5) |
Pencerede itiş seçimde yok (BTC t 1.1). Önceden yazılmış "pencere sonrası dönüş" BTC'de seçimde güçlü (t −4.0; plasebo saatleri içinde de en uç
iki saat 16 ve 17); son 11 ayda aynı işaret ama ~0.
Post-hoc (işlem olarak önceden tanımlanmamıştı): BTC pencere sonrası dönüş işlemi (|z(F)| ≥ 1, −sign(F), 16→18 NY) seçim n 129, maker net
+14.3 bps (t 3.6), yarılar +19.8 / +9.8 → son 11 ay n 67, −2.3 bps (t 0.2). ETH seçim +7.2 (t 1.0), 11 ay −13.1. 2024–25'te çalışmış, sönmüş.

## Z3 — funding ödeme saatinden kaçış
| | ödeme öncesi saat c (t) seçim / 11 ay | ödeme sonrası saat | öncesi işlem maker bps (t) seçim / 11 ay |
|---|---|---|---|
| BTC | −1.74 (−1.43) / +3.34 (1.17) | +0.09 (0.07) | −1.5 (−0.4) / −7.0 |
| ETH | −1.45 (−1.48) / −1.67 (−0.44) | +1.74 (1.34) | −4.2 (−0.9) / −7.2 |
| SOL | +0.23 (1.18) / −1.07 (−0.39) | +0.08 (0.76) | −0.6 (−0.1) / −9.9 |
BTC/ETH'de beklenen işarette zayıf iz (t ≈ −1.5), eşik altında; işlemler maker'la bile negatif.
Not: Z3 plasebo saatleri (T−3 … T−7) beklenen funding'i hesaplayan premium penceresiyle çakışıyor → kurgu gereği kirli (SOL'da t 10.9), yorumlanmadı;
ana test (T−1 → T) bu pencerenin dışında.

## Hüküm
REJECTED (işlem). Zorunlu akışların en güçlü izi ETF sonrası dönüş (BTC, 2024–25), ama son 11 ayda yok. Tekrarlanan desen: zorunlu / sıkışma kaynaklı
kısa vadeli izler 2022–25'te var, 2025-11 sonrasında sönmüş.
