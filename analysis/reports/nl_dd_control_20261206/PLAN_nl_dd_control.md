# Ön-Kayıtlı Araştırma Planı: `NL_TP50` Drawdown & Risk Bütçesi Kontrolü (`nl_dd_control_20261206`)

- **Tarih:** 2026-12-06
- **Protokol:** `docs/RESEARCH_PROTOCOL.md` (kod yazılmadan ve sonuç üretilmeden önce commit edilir).
- **Baz Strateji:** `NL_TP50` (`tools/nl_quant_exits.py`, `461` olay, `D=10`, `H=28`, `STOP=1.50`, `TP=0.50`, `BTC` hedge; baz `Sh 1.29`, `Tot +1073%`, `MaxDD -50.0%`, `Ulcer 19.02`, `test 1.13`).
- **Mekanizma Gerekçesi (DD Otopsisi):**
  - 5 yılın 4'ünde `NL_TP50`'nin DD'si `-7%..-28%`; `-50.0%` DD tek bir 84 günlük listeleme fırtınasında (`2025-07-14 → 2025-10-06`, `max_open=19`, `mean_open=12.9`, `σ=%17–40/gün` manipülasyon coinleri) oluştu.
  - Mevcut sabit `%10` slot kuralı hem sakin dönemle fırtına dönemini aynı riskte tutuyor hem `σ=%40/gün` coin'e `σ=%6/gün` coinle birebir aynı ağırlığı veriyor.
  - Tüm günlük ölçekleme kurallarında her ağırlık değişimine tam **`20 bps`** (`15 bps` coin + `5 bps` hedge) rebalance maliyeti düşülür; ayrıca **sıfır ekstra rebalance** üreten giriş-bazlı ölçekleme kuralları da ayrı test edilir.

---

## Kilitli Adaylar (`2` Aile, Toplam `5` Sabit Kural — Optimizasyon Yok)

### Aile 1 (`nl_daily_vt_v1`, `m=2`): Günlük Portföy Volatilite Hedefleme (Tam `20 bps` Rebalance Maliyetli)
Baz `NL_TP50` portföyünün bir önceki güne (`t-1`) kadar gerçekleşen 20 günlük yıllıklandırılmış volatilitesi `vol20(t-1)` kullanılır (`min_periods=10`, tamamen nedensel). Gün `t`'de her açık pozisyonun hedef ağırlığı `m(t) = clip(target_vol / vol20(t-1), 0.25, 1.0)` ile çarpılır ve `|w(t) - w(t-1)|` değişiminin tamamına `20 bps` rebalance komisyonu uygulanır (`2×` stres de ölçülür).

1. **`NL_DAILY_VT20`**: `target_vol = 0.20` (`%20` yıllık hedef vol).
2. **`NL_DAILY_VT25`**: `target_vol = 0.25` (`%25` yıllık hedef vol).

### Aile 2 (`nl_entry_sizing_v1`, `m=3`): Giriş-Kilitli Risk Boyutlama (**Sıfır Ekstra Rebalance Maliyeti**)
Pozisyon açıldığı gün (`E`) tek seferde boyutlandırılır, 28 gün boyunca ağırlık değiştirilmez (yalnız standart `min(SLOT, 1/n_eff)` havuz normalizasyonu geçerlidir):

3. **`NL_ENTRY_VT20`**: Yeni pozisyonun giriş çarpanı `mult_E = clip(0.20 / port_vol20(E-1), 0.25, 1.0)`.
4. **`NL_COIN_IVOL`**: Coin'in giriş öncesi ilk 10 gündeki (`L .. E-1`) günlük getiri standart sapmasına (`sig_pre`, min 5 gün, eksikse `0.08`) göre `mult_E = clip(0.08 / sig_pre, 0.30, 1.0)`.
5. **`NL_ENTRY_VT20_IVOL`**: `mult_E = clip(0.20 / port_vol20(E-1), 0.25, 1.0) * clip(0.08 / sig_pre, 0.30, 1.0)` (alt sınır `0.20`).

*(Betimleyici/diagnostic — kapı dışı): Kazanan kuralların `ETH` (`≥$200`) ve `SOL` (`≥$50`) küçük sermaye hedge üzerindeki performansı, aynı risk/DD düzeyine ölçeklenmiş yıllık getiri (`CAGR`) ve 3-motor portföy sinerjisi.*

---

## Ön-Kayıtlı Geçme Kapıları (`PAPER-IZLEME` için Tümü `True`)

1. **Parity:** `mult = 1.0` sabitken `nl_quant_exits.py` `NL_TP50` günlük net serisiyle `< 1e-12` eşlik.
2. **`paired_p`**: Aylık blok eşleştirilmiş bootstrap (`N=2000`, `seed=20261206`) `P(ΔSharpe <= 0) <= 0.10`.
3. **`family_q`**: Aile içi BH FDR `q <= 0.20`.
4. **`dd_cut`**: MaxDD baz `NL_TP50` (`-50.0%`)'den en az **`15pp` daha iyi (`>= -35.0%`)** ve Ulcer Index en az `%30` daha düşük.
5. **`periods_ok`**: `h1 (2022–23)`, `h2 (2024)`, `test (2025–26)` dönemlerinden en az `2/3`'ünde `ΔSharpe >= 0` ve `test` Sharpe `>= 0.80`.
6. **`cost2x_ok`**: Rebalance + giriş/çıkış maliyetleri **`2×`** yapıldığında hâlâ `ΔSharpe > 0` ve `Sharpe >= 1.20`.
7. **`ex5_ok`**: En iyi 5 gün çıkarıldığında hâlâ `ΔSharpe > 0`.

---

## Kayıt ve Raporlama
- Tüm 5 kural (başarılı veya başarısız) `analysis/reports/trial_ledger.jsonl` dosyasına yazılır.
- Çıktılar: `analysis/reports/nl_dd_control_20261206/RESULTS_nl_dd_control.md` ve `raw/nl_dd_control.json`.
- Birim testleri: `tests/test_nl_dd_control.py`.
