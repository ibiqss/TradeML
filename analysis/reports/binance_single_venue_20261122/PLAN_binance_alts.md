# Tek borsa (Binance USD-M) altcoin adayları: Haftalık Kesitsel Momentum + Ekstrem Negatif Funding (ön kayıt, 2026-11-22)

**Ön kayıt:** Bu plan, aşağıdaki iki strateji ailesinin getirileri çalıştırılmadan önce yazılmıştır. Hyperliquid ve iki-borsa arbitrajı kapsam dışıdır; tüm kurallar **yalnız Binance USD-M Futures** üzerinde, küçük sermayede ($100–$300, $5 min notional altcoinler) uygulanabilir olacak şekilde tasarlanmıştır.

## 1. Evren ve nedensellik kuralları
- **Kaynak:** Yerel `data/snapshots/xcoins*` altındaki 52 Binance USD-M altcoini (delist edilmiş `FTT, EOS, FTM, BLZ` dahil, her coin için en uzun kapsamlı `klines_1h` ve `funding` dosyası) + `refresh_20261014` (BTC/ETH/SOL).
- **Dinamik likidite filtresi (point-in-time):** Karar anı `t` (00:00 UTC) itibarıyla bir coin yalnız şu şartlarla uygundur:
  1. En az 30 günlük geçmiş fiyat verisi var (`close` sonlu),
  2. Son 30 gün medyan günlük dolar hacmi (`quote_volume`, `t` öncesinden) `≥ 10M USD`.
- **Delist / veri kesilmesi:** Açık pozisyondaki bir coinin verisi erken biterse son geçerli kapanıştan **100 bps ceza** ile kapatılır (hayatta kalma yanlılığı yok).
- **Dönemler (`research_core` standardı):** `half1` (`2022-03-01 → 2024-01-01`), `half2` (`2024-01-01 → 2025-11-01`), `test` (`2025-11-01 → 2026-10-14`), `all` (`2022-03-01 → 2026-10-14`).
- **Maliyet ve funding:** `REAL_USDT_BNB` taker **5 bps / taraf** (`research_core.COST_PROFILES["REAL_USDT_BNB"]["taker_side"]`), gerçek Binance 8s funding ödemeleri açık pozisyonlara saatlik/günlük birebir yazılır. Stres testi: **2× maliyet (10 bps / taraf)**.

---

## 2. Aile 1 — Haftalık Kesitsel Momentum (`XS_MOM`, piyasa-nötr)
- **Mekanizma:** Altcoinlerde 1–3 haftalık ufukta görece güç devam eder; haftada 1 kez (Pazar 00:00 UTC) yeniden dengeleme komisyonu düşük tutar, dolar-nötr Long/Short sepet piyasa yönü riskini azaltır.
- **Sıralama skoru:** `t` anında bilinen kapanışlarla risk-ayarlı geçmiş getiri `r_L / σ_30d` (`σ_30d`: son 30 gün günlük getiri std'si).
- **Pozisyon:** En yüksek `K` coin **LONG** (`+1/(2K)`), en düşük `K` coin **SHORT** (`−1/(2K)`), toplam brüt `1.0`, net maruziyet `0.0`. Yalnız ağırlık değişimi (ciro) komisyon öder. En az `2K + 4` uygun coin gerekir.
- **Sabit 3 varyant (parametre taraması yok):**
  1. `XSM_7D_K4`: `L = 7 gün`, `K = 4` (4 LONG + 4 SHORT).
  2. `XSM_14D_K4`: `L = 14 gün`, `K = 4`.
  3. `XSM_7_21_K4`: `0.5 × z_cs(r_7/σ_30) + 0.5 × z_cs(r_21/σ_30)` kesitsel z-skoru ortalaması, `K = 4`.
- **Betimleyici ek kontroller (karara girmez):** `K = 3` (6 coin, $100 hesap için), 1 gün gecikme (Pazartesi 00:00 giriş).

---

## 3. Aile 2 — Tek Borsa Ekstrem Negatif Funding (`EXT_NEG_FUND`)
- **Mekanizma:** Binance USD-M'de likit bir altcoinin son 24 saatlik (gerçekleşmiş) ortalama funding oranı aşırı negatife indiğinde, aşırı short yığılması nedeniyle LONG tarafı hem yüksek pozitif funding alır hem short-squeeze potansiyeli taşır.
- **Karar:** Günlük 00:00 UTC; son 24 saatte en az 2 funding ödemesi olan ve ortalaması eşik altındaki uygun altcoinlerde **1 birim LONG + `β` birim BTC SHORT** (`β`: son 60 gün OLS, en az 40 gün, `[t−60g, t−1g]`, nedensel; `β < 0` ise atlanır).
- **Tutma:** Sabit `3 gün` (72 saat, 00:00 → 00:00); aynı coinde açık işlem varken yeni işlem açılmaz (örtüşme yok).
- **Portföy MTM:** Her aktif olay `%25` altcoin notional alır; aynı gün 4'ten fazla olay açıksa toplam brüt altcoin notional `%100` olacak şekilde orantılı ölçeklenir.
- **Sabit 2 varyant (parametre taraması yok):**
  1. `ENF_3BP_H3`: son 24s ort. funding `≤ −0.03% / dönem` (`≤ −3 bps`, yıllık `≤ −%33`).
  2. `ENF_5BP_H3`: son 24s ort. funding `≤ −0.05% / dönem` (`≤ −5 bps`, yıllık `≤ −%55`).
- **Betimleyici ek kontroller (karara girmez):** Beta-hedge olmadan çıplak LONG (fiyat vs funding ayrımı) ve ETH/SOL hedge kıyaslaması.

---

## 4. Kontroller ve karar ölçütü (sonuçlardan önce sabit)
Her iki aile ayrı değerlendirilir (`docs/RESEARCH_PROTOCOL.md`, 2026-10-23 / 2026-11-09):
1. **Blok bootstrap (14 günlük blok, 2.000 çekiliş):** Tüm dönem (`all`) tek yönlü `P(Sharpe ≤ 0) ≤ 0.10`.
2. **Aile içi Benjamini–Hochberg:** `q ≤ 0.20` (Aile 1: 3 varyant, Aile 2: 2 varyant).
3. **Dönem tutarlılığı:** `half1`, `half2` ve `test` ayrı ayrı **Sharpe ≥ 0**.
4. **Maliyet stresi:** 2× maliyet (10 bps / taraf) altında tüm dönem **Sharpe > 0**.
5. **Rastgele kontrol:**
   - `XS_MOM`: aynı haftalarda aynı `K` ile rastgele coin seçimi (500 çekiliş), `p_rand ≤ 0.10`.
   - `EXT_NEG_FUND`: aynı coin / aynı takvim ayı rastgele giriş (2.000 çekiliş), `p_month ≤ 0.10` ve en az 30 olay.
6. **Portföy katkısı & düzenlilik:** `research_core.contribution` (CROWD-F1 korelasyonu + üçlüye katkı), pozitif ay %, MaxDD %, en kötü ay %, en uzun su altı gün, en iyi 5 / 20 gün çıkarılınca Sharpe.
7. **Hüküm:** Tüm şartları geçen aday **`PAPER-İZLEME`** (son 11 ay görülmüş dönem olduğu için direkt `KABUL` verilmez); aksi halde **`RED`**.
