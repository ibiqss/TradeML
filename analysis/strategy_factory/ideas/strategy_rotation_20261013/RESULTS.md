# Strateji rotasyonu — sonuçlar (2026-10-13, keşif, kanıt değil)

Plan: PLAN.md (commit 357f719a, sonuçtan önce). Araçlar `tools/strategy_library.py` (182 akış) ve `tools/strategy_rotation.py`;
ham rotation.json, library.parquet. Değerlendirme 2023-01 → 2026-10 (her ay yalnız geçmişle seçim); son 11 ay 2025-11 → 2026-10.

| kural | yıllık % | Sharpe | maks DD % | toplam % | son 11 ay % | 2023 | 2024 | 2025 | 2026 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **N6 K5 (ana)** | −2.6 | −0.17 | −24.8 | −13.1 | **−22.5** | −6.8 | 6.2 | 4.8 | −16.2 |
| N3 K3 / K5 / K10 | −9.6 / −12.8 / −6.9 | <0 | | | −11 / −22 / −14 | | | | |
| N6 K3 / K10 | −6.2 / −7.1 | <0 | | | −32 / −20 | | | | |
| N12 K3 / K5 / K10 | +3.8 / +1.8 / +1.1 | 0.39 / 0.16 / 0.09 | | | +1 / −11 / −9 | | | | |
| tüm akışlar eşit risk | −5.2 | −1.23 | −20.9 | −18.0 | −3.3 | | | | |
| TREND_LONG | +9.8 | 1.32 | −7.1 | +43.4 | +2.8 | 24.1 | 9.8 | 2.2 | 2.9 |

- Strateji momentumu (son N ay Sharpe sırası → sonraki ay getirisi, aylık sıra korelasyonu): N3 0.077 (t 1.56), N6 0.101 (t 1.96),
  N12 0.145 (t 2.84). Sıralamada bilgi var.
- Ama en üstteki K akışı seçmek kaybettiriyor; null (her ay rastgele 5 akış): gerçek −13.1% vs medyan −23.1%, pay 0.234.
- Önceden sabit okuma: **rotasyon bilgi taşımıyor** (Sharpe eşit-risk tümünden yüksek ama null payı > 0.10).
- Neden: kütüphanenin çoğu negatif beklentili (tümü eşit risk −18%); tepe seçimler kısa şans serileri (2026-05 → 08 hep mean-reversion
  SHORT bacakları) ve hemen dönüyor; düşük oynaklıklı akışlar %15 hedefine 3x'e kadar büyütülünce kayıplar büyüyor.
