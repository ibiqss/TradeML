# Bağımsız bacaklar — Coinbase primi, DefiLlama — sonuç (2026-11-25)

Plan: [PLAN_indep_legs.md](PLAN_indep_legs.md) (commit d83cd3a8, sinyal verisinden önce). Araç `tools/indep_legs.py`, veri `tools/indep_legs_data.py`
→ `data/snapshots/indep_legs_20261125` (sha256 manifest), testler `tests/test_indep_legs.py` (5/5). Ham: `raw/indep_legs.json`,
`raw/grid_daily.parquet`. Defter: `XPREM_CB_S3_K5`, `DEFI_FEES_G_K5` + `*_GRID`.

**XPREM_KR (Upbit primi) koşulmadı.** Kullanıcı iki sonuçtan sonra kapattı; Upbit indirmesi yarıda (125 / 285 market) durduruldu, deftere girmedi.
BH bu yüzden üç değil iki birincil üzerinde. Not: plandaki "m_i · B_i" ifadesi, kodda bir coinin fiyatı olarak B_i / m_i (`1000X` perp fiyatı / 1000)
şeklinde uygulandı; amaç aynı.

## Hüküm: 2 / 2 RED

| | Sharpe (2022-03 → 2026-10) | toplam | yıllık Sharpe 22 / 23 / 24 / 25 / 26 | ızgara seçim medyanı (PBO) | F1 korelasyonu | gün başı coin |
|---|---|---|---|---|---|---|
| XPREM_CB (Coinbase primi, FOLLOW, S3 K5) | −0.36 | −%23.7 | +0.1 / −0.6 / −1.6 / +0.5 / +0.2 | −0.41 (0.39) | 0.03 | 44 |
| DEFI (ücret büyümesi, K5) | −0.06 | −%7.8 | +0.6 / 0.0 / −0.6 / +0.2 / −0.4 | 0.00 (0.67) | 0.01 | 42 |

Kapılar: ikisi de `evaluate_series` RED (p 0.82 / 0.54), ızgara, 2 × maliyet ve 2024+ kapılarında kaldı. Yalnız bağımsızlık kapısını geçti.

## Okuma
- **Coinbase primi:** fiyat kısmı zaten hafif eksi (long tarafı −%16, short tarafı +%6.8). Devir günde %24, maliyet −%31, funding +%16.5.
  Ters yön de maliyeti karşılamazdı (fiyat kısmı ~+%9) ve yön sonradan seçilmez.
- **DefiLlama:** ücret, gelir ve TVL büyümesinin üçü de haftalık ufukta token fiyatını açıklamıyor. Izgaranın hepsi −0.4 … +0.24 arasında,
  PBO 0.67. Gelir sinyali biraz daha iyi (+0.2), ama o da gürültü düzeyinde.
- İkisi de F1'den tamamen bağımsız, ama bağımsız gürültü sepete getiri eklemiyor (F1'e eşit riskle eklenince test Sharpe'ı 1.64 → 1.02 / 0.46).
