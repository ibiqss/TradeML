# CROWD_MA200 risk kontrolü — sonuçlar (2026-10-13, keşif, kanıt değil)

Plan: PLAN.md (commit 70764ffc). Araç `tools/crowd_risk.py`; ham crowd_risk.json.

## Kayıp teşhisi (taban, 2022-03 → 2026-10)
En kötü düşüşler: 2024-08-08 → dip 2025-04-07 → toparlanma 2025-07-16: **−25.3%, 341 gün**; 2022-09 → 11: −18.0% (48 g);
2026-02 → 06: −17.8% (117 g); 2025-07 → 11: −16.7% (123 g); 2025-11 → 2026-02: −16.3% (74 g).
En kötü günler −5 … −7% (2022-03-09 −7.2%, 2026-02-06 −6.8%, 2026-02-25 −6.0%). En uzun zararlı gün serisi 8.
Katkılar (24 saatlik karar başına):
- SMA ile aynı yönlü kararlar: 1 668 karar, toplam +221.7%, ort. +13.3 bps; **SMA'ya ters kararlar: 1 875 karar, +32.8%, ort. +1.8 bps**
  (yarım boyutta bile riskin yarısını taşıyıp getirinin ~%13'ünü veriyor).
- Coin: SOL +126.7% (10.8 bps), ETH +66.3%, BTC +61.5%. Taraf: long +150.4%, short +104.1%. |z| kovası: >1 daha iyi (8.3 bps vs 5.6).

## Risk ızgarası (24 nokta; seçim Calmar platosu)
| | seçim toplam / Sharpe / DD / Calmar | test (son 11 ay) toplam / DD / en kötü ay | son 3 ay |
|---|---|---|---|
| taban | +364% / 1.42 / −25.3% / 2.05 | +51.4% / −17.8% / −5.5% | +2.7% |
| seçilen: 1.5×ATR stop | +370% / 1.43 / −24.2% / 2.16 | +46.4% / −17.4% / −5.5% | +0.5% |
| OI filtresi | +126% / −21.0% / 1.18 | +45.1% / −12.2% / −3.3% | −2.3% |
| ters oynaklık boyutu | +386% / −27.3% / 1.97 | +87.7% / −20.0% / −6.8% | +4.9% |
| ters oynaklık + OI + aşırı vol'de düz | +71% / −21.9% / 0.72 | +69.4% / **−9.3%** / −3.0% | −1.5% |
Izgaranın test dağılımı: 24/24 pozitif, medyan +65%, medyan DD −14%.
Okuma: seçim döneminde Calmar'a göre tabanı belirgin geçen kontrol yok; stoplar 24 saatlik tutmada neredeyse hiç devreye girmiyor.
Düşüşü azaltan kontroller (OI filtresi, aşırı oynaklıkta düz) seçim döneminde getiriyi yarıdan fazla kesiyor. En temiz risk kolu: SMA'ya ters
kararları atmak (q = 0; ayrı ölçüm: seçim +285% / Sharpe 1.38 / DD −22.6%, test +55.9% / DD −13.4%) ve pozisyon boyutu.
