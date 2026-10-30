# Plan — eski taramalar gerçek maliyetle (2026-10-31, sonuçlardan önce yazıldı)

Soru: eski taramaların çoğu gidiş-dönüş 20 bps taker maliyeti kullandı. Gerçek maliyet (USDT + BNB, 2026-10-18 tablosu) taker 2 × 4.5 bps + yarım spread
≈ 10 bps. Brüt kârı işlem başı 10–20 bps arasında kalan kurallar yanlış maliyet yüzünden reddedilmiş olabilir mi?

Yöntem: her araç kendi kodu ve kendi kabul kuralıyla, yalnız taker gidiş-dönüş maliyeti 0.002 → 0.001 değiştirilerek yeniden çalıştırılır
(`tools/cost_recheck.py`; modül sabiti ya da satır içi sabit; maker maliyetleri dokunulmaz). Çıktılar `analysis/generated/cost_recheck/<araç>`
altına yazılır, orijinal raporlar değişmez.

Araçlar: playbook_study, playbook2_wf, playbook_param_wf, intraday_atlas, confluence_atlas, exit_policy_study, long_hold_study, liquidity_sweep,
alpha_validation e1. (breakout15m zaten gerçek ücretle; decision_frequency kayıtlı brüt değerlerle ayrıca okunur; market_story kendi maliyet sabiti yok.)

Karar kuralı (sabit):
- "Dirilen" = aracın kendi `passed` / kabul ölçütü 20 bps'te başarısız, 10 bps'te başarılı.
- Bu veri daha önce incelendi; dirilen bir kural en fazla PAPER-İZLEME adayı olur ve ayrıca son 11 ayda (test) net > 0 ve CROWD-F1 + K2C4
  portföyüne katkı (`research_core.contribution`, P(kazanç ≤ 0) ≤ 0.10) şartını sağlamalı.
- Hiçbir şey dirilmezse: "maliyet varsayımı reddedilen kuralları öldürmedi" kaydı düşülür ve konu kapanır.
