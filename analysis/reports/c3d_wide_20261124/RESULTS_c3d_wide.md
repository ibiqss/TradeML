# C3D geniş evren — sonuç (2026-11-24)

Plan: [PLAN_c3d_wide.md](PLAN_c3d_wide.md) (commit 9ccff464, veri inmeden ve sonuçlardan önce). Araçlar `tools/c3d_wide_data.py`, `tools/c3d_wide.py`;
testler `tests/test_c3d_wide.py` (4/4). Ham `raw/c3d_wide.json`, `raw/c3d_wide_daily.csv`. Veri `data/snapshots/c3d_wide_20261124`
(53 perp + 53 spot, 1d, Vision S3, sha256 manifest; eksik 0). Defter: `C3D_WIDE20` (RED).

**Uygulama doğrulaması:** aynı kod BTC/ETH/SOL'de eski araçla (aggTrades 1h, `C3D_flow_N24|H1`) aynı 72 aktif günü buluyor. Günlük net
korelasyonu 0.93; fark saatlik / günlük maliyet hesabından geliyor. BTC/ETH/SOL Sharpe 0.95 (eski seçim 0.71 / son 11 ay 1.66).
(JSON'daki `parity_ref3_vs_old_tool: null` sütun adı hatasıydı; araçta düzeltildi, değer ayrıca hesaplandı: 0.93.)

## Hüküm: RED — kural BTC/ETH/SOL dışına taşınmıyor

| kapı | sonuç | eşik | |
|---|---|---|---|
| 1. `evaluate_series` | Sharpe **−0.35**, p 0.80; half1 −1.47 / half2 0.65 / test −1.05 | p ≤ 0.10, üç dönem ≥ 0 | KALDI |
| 2. dairesel kaydırma | seçim −0.23, p 0.39 (rastgele medyan −0.34) | p ≤ 0.05 | KALDI |
| 3. eşik platosu (9 hücre) | medyan −0.08 (−0.47 … +0.23) | > 0 ve ≥ 0.5 × birincil | KALDI |
| 4. yoğunlaşma | toplam −%5.4; en iyi 5 olay çıkınca −%9.6 | > 0 | KALDI |
| 5. bağımsızlık | F1 −0.01, H −0.01 | ≤ 0.3 | geçti |

- **662 coin-olay** (yılda 111–164; BTC/ETH/SOL'deki 37'nin ~18 katı). İsabet %49.7, olay başı **−11 bps**. Yıllık Sharpe 2022 −1.97 · 2023 −0.85 ·
  2024 0.13 · 2025 0.47 · 2026 −0.07.
- Uzun ve kısa tarafın ikisi de negatif (−0.30 / −0.19). 2 × maliyette −0.56. 23 coin birlikte (BTC/ETH/SOL dahil) −0.21.
- Coin başına dağılım işaretsiz: 50 coinin yarısı pozitif, yarısı negatif, olay sayıları küçük. Pozitif uçlar (BONK 2.13 / 15 olay, FIL 2.28 / 5)
  gürültü düzeyinde.
- Portföy: H + λ × C3D (λ 5.0) Sharpe 2.15 → 1.85, eşleştirilmiş kazanç −0.30 (P 0.96). Kol adayı değil.

## Okuma
Spot alıcısının perp agresörlerine karşı haklı çıkması BTC/ETH/SOL'e özgü görünüyor. Muhtemel neden: bu üç coinde spot akışı kurumsal ve
ETF kaynaklı, altcoinlerde ise spot hacmin önemli kısmı aynı perakende ya da piyasa yapıcı. Ama bu bir açıklama, kanıt değil. Pratik sonuç
net: 37 olaylık BTC/ETH/SOL kabulü coin boyutunda örneklem dışına çıkınca tutmadı. Eski kabulün kendisi de büyük ihtimalle şans (az olay,
kazancın %86'sı 5 olayda).

## Karar
- C3D_WIDE20 RED. Paper kaydı yok.
- BTC/ETH/SOL C3D'nin PAPER_TRACK adaylığı bu sonuçla zayıfladı; yeniden açılmaz.
