# C3 (spot–perp akış ayrışması) CROWD doğrulayıcısı olarak — ön kayıt (2026-10-17, sonuçlardan önce)

Kullanıcı: C3 tek başına seyrek; diğer sinyallere yardımcı olabilir. Araç `tools/c3_layer.py`; veri spot ve perp 1h aggTrades akışı
(spot mumlarıyla birebir aynı), 24 saat penceresi, 90 günlük z (`spot_whales_c3.daily_feats`). M = P3 limit emirli CROWD (seçim 1.56, son 11 ay 1.55).
- L1 OLAY: C3D (spot z·d ≥ 1 ve perp z·d ≤ −1) CROWD işlem yönüyle aynı → ×1.5, ters → ×0.5, yoksa ×1.
- L2 SÜREKLİ: a = (spot z − perp z) / 2 × CROWD işlem yönü; a'nın 365 günlük yüzdeliği (min 120) → 0.5 / 1 / 1.5 (yüksek = spot bizim yönümüzde
  alıcı, perp karşı tarafta → büyüt).
Kabul (her biri): seçim Sharpe ≥ M + 0.05 ve son 11 ay Sharpe ≥ M + 0.05 ve seçimin iki yarısında da M'nin o yarıdaki değerinden düşük değil.
Dairesel kaydırma p (akış serileri 500 kez ≥ 90 gün) raporlanır.
