# EXEC_LOT_AUDIT — küçük sermayede lot yuvarlaması (2026-10-16, mühendislik simülasyonu, seçim değil)

Araç `tools/crowd_lot_audit.py`; JSON `lot_audit/`. P3 CROWD_MA200, limit emir, sabit sermaye (bileşik yok). Yürütücü kuralı
(`tools/crowd_live.py`): adet = hedef / fiyat, lot adımına en yakına yuvarla; min işlem tutarının altındaysa ya da yuvarlama hedefin
2 katını aşıyorsa 0. Lotlar bugünkü fiyatla sabit (BTC 0.001 = 82 $, ETH min 20 $, SOL min 5 $). İdeal (lotsuz) 1x: Sharpe 1.56, yıllık
oynaklık %33.7, DD −22.8.

## Yürütücü bugün ne yapıyor
- 300 $, 1x: BTC tam boyut hedefi 100 $ → 0.001 BTC = 82 $ (×0.82); yarım boyut hedefi 50 $ → yine 82 $ (×1.64, ROUNDING_TOO_COARSE
  sınırı 100 $ olduğu için açılıyor). Yani zayıf (SMA200'e ters) BTC işlemleri tam boyutla açılıyor.
- 100 $, 1x: BTC hiç açılmıyor (hedef 33 $ < 41 $ yuvarlama eşiği), ETH yarım boyutun %60'ı min tutar yüzünden atlanıyor.

| sermaye | kaldıraç | yürütücü (EXEC) Sharpe tüm / seçim / 11 ay | BTC-ters-SMA düz (B) | not |
|---|---|---|---|---|
| 100 $ | 1x | 1.57 / 1.50 / 1.81 | aynı | BTC yok, ETH yarımlar atlanıyor; oynaklık %24.8 |
| 300 $ | 1x | 1.50 / 1.50 / 1.53 | **1.58 / 1.59 / 1.58** | EXEC'te BTC ort. ×1.21 boyut |
| 500 $ | 1x | 1.56 / 1.56 / 1.55 | 1.59 / 1.60 / 1.57 | lot sorunu yok |
| 1000 $ | 1x | 1.56 / 1.56 / 1.55 | 1.59 / 1.60 / 1.57 | |
| 300 $ | 2x (Çözüm A) | 1.56 / 1.55 / 1.57 | 1.59 / 1.59 / 1.58 | oynaklık %64, DD −%42 |

## Okuma
- Çözüm A (2x doğal): lotu oturtur ama oynaklık ~%65, geçmiş DD −%42 — kullanıcının 1x kararıyla çelişir.
- Çözüm B (BTC'de SMA200'e ters işlemleri düz geçmek): 300 $'da yürütücünün kalitesizleşmesini (1.50) tamamen telafi ediyor (1.58) ve her
  sermaye seviyesinde idealden hafif iyi (+0.03). Not: aynı şeyin tüm coinlerde uygulanması (Q0 varyantı) daha önce ön kayıtlı
  varyant testinde barı geçmemişti; burada yalnız BTC ve yalnız lot gerekçesiyle, görülmüş veride — kanıt değil, mühendislik tercihi.
- 1x doğal maruziyetin oynaklığı ~%34'tür; −%15 kill-switch bu ölçekte geçmişte tetiklenirdi (DD −%23). −%15 yalnız %15 oynaklık
  hedefiyle (≈ 0.45x doğal) tutarlıdır.
