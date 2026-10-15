# CROWD_MA200 ve varyantları 13 ek coinde — sonuçlar (2026-10-15; görülmüş tarih, betimleyici)

Plan: PLAN.md (57099fa8) + Ek 1 (db40ca7a), Ek 2 (528f69ce), Ek 3 (92aac870), Ek 4 (2f2a9cf2), hepsi tam sonuçlardan önce.
Araç `tools/crowd_multicoin.py`, `tools/crowd_coin_traits.py`; ham `crowd_multicoin.json`, `crowd_coin_traits.json`.
Eksik: FIL (indirme kullanıcı isteğiyle durduruldu; `--allow-missing=FIL`). B grubu (XRP/BNB/DOGE/ADA/LINK) xcoins_20261013'ten (2026-10-10'a kadar).
Bybit hesap oranı 13 coinin hepsinde 2022-01'den var.

## Coin bazında (tek coin tam boyut; seçim 2022-03 → 2025-10, Sharpe)
| coin | kendi sinyali (BASE) | kabul | BTC sinyali (BTCSIG_BTCREG) | BTC sinyaliyle kabul | BASE son 11 ay |
|---|---|---|---|---|---|
| NEAR | 1.28 | ✓ | 1.16 | ✓ | −58% |
| BCH | 0.95 | ✓ | 0.82 | ✓ | +33% |
| DOGE | 0.91 | ✓ | 1.21 | ✓ | +24% |
| ADA | 0.69 | ✗ | 0.97 | ✓ | +35% |
| DOT | 0.67 | ✗ | 0.71 | ✓ | +25% |
| ATOM | 0.67 | ✗ | 0.50 | ✗ | −42% |
| ETC | 0.59 | ✗ | 0.86 | ✓ | +53% |
| AVAX | 0.53 | ✗ | 1.28 | ✓ | −14% |
| TRX | 0.30 | ✗ | −0.15 | ✗ | −4% |
| BNB | 0.23 | ✗ | 0.73 | ✓ | −2% |
| XRP | 0.12 | ✗ | 0.69 | ✗ | +13% |
| LINK | 0.05 | ✗ | 1.01 | ✓ | +55% |
| LTC | −0.86 | ✗ | 0.11 | ✗ | +22% |
Referans: BTC 1.00, ETH 0.85, SOL 1.11. BASE ile 13 coinden 3'ü kabul; BTC sinyaliyle 9'u. BTC sinyali 13 coinin 10'unda kendi sinyalinden iyi.

## Portföyler (P3-BASE'e risk eşitli; seçim yıllık % / Sharpe / maks DD / Calmar; son 11 ay toplam / Sharpe / DD; son 3 ay)
| portföy | seçim | son 11 ay | son 3 ay |
|---|---|---|---|
| P3 BASE (BTC/ETH/SOL) | 51.8 / 1.42 / −25.3 / 2.05 | +52.1 / 1.42 / −17.8 | +4.4 |
| **PK BASE (P3 + NEAR, BCH, DOGE)** | **75.6 / 1.86 / −21.5 / 3.52** | +28.2 / 1.19 / −19.8 | −7.9 |
| PALL BASE (16 coin, filtresiz) | 42.0 / 1.22 / −33.2 / 1.26 | +27.5 / 1.44 / −10.3 | −1.9 |
| PB (P3 + BTC sinyaliyle kabul 9 altcoin) | 45.6 / 1.30 / −30.8 / 1.48 | +22.9 / 0.78 / −23.7 | +15.9 |
| PD (iki onay, 13 altcoin) | 41.9 / 1.22 / −31.0 / 1.35 | +33.8 / 1.34 / −15.5 | +6.8 |
| PH (yüksek beta + oynaklık boyutu, 7 altcoin) | 45.3 / 1.29 / −27.0 / 1.67 | +40.2 / 1.18 / −20.5 | +16.9 |
| PT (özellik filtresi: NEAR, ETC, DOGE, LINK; kısmen veriden esinlenmiş) | 57.1 / 1.52 / −31.6 / 1.81 | +37.8 / 1.83 / −10.2 | −6.6 |

Altcoin bacağı P3'e göre (tüm dönem): PB korelasyon 0.66, kalan alfa +5.6%/yıl t 0.32; PD 0.63, +4.5% t 0.45; PH 0.65, +12.0% t 0.60;
PT 0.25, +25.5% t 1.73 (son 11 ayda korelasyon −0.38).

## Önceden yazılı kararlar
- Seçilen: **PK BASE** (seçim Calmar 3.52 vs P3 2.05) → kurala göre ayrı paper kaydı olarak eklenir. **Uyarı:** PK'nin seçim üstünlüğü büyük ölçüde
  kabul filtresinin kendisinden (seçim döneminde iyi olan coinleri seçmek). Filtresiz PALL seçimde P3'ten kötü (1.26). Son 11 ayda PK P3'ün
  altında (+28% / 1.19 vs +52% / 1.42); NEAR son 11 ayda −58%. Bu bir uyarı işaretidir, kanıt değil.
- PB, PD, PH, PT: Calmar eşiğini geçmedi. Altcoin bacaklarının P3'ten bağımsız alfası istatistiksel olarak sıfırdan ayrışmıyor (t < 1), PT hariç
  (t 1.73, düşük korelasyon) — PT kısmen veriden esinlendiği için yalnız izlenecek aday.

## Coin özellikleri (Ek 3; 16 coin, Holm düzeltmeli)
- **OI/hacim ↔ BTC sinyalinin Sharpe'ı: rho −0.69, Holm p 0.046 → ilişki var.** Hacme göre az pozisyon tutulan (hızlı dönen, spekülatif) coinlerde
  BTC sinyali daha iyi çalışıyor.
- **Kalabalık hareketliliği ↔ kendi sinyalinin Sharpe'ı: rho +0.63, Holm p 0.097 → ilişki var (sınırda).** L/S oranı günden güne çok oynayan
  coinlerde kendi kalabalık sinyali çalışıyor.
- Hacim, OI büyüklüğü, long eğilimi: ilişki yok.
- Not: bu iki ilişki 7 coinlik ara sonuçta fark edilmişti; sonradan eklenen 9 coin aynı yönde (kesit içi bağımsız teyit, ama zaman olarak aynı dönem).
