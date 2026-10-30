# Eski taramalar gerçek maliyetle — sonuç (2026-10-31)

Plan: [PLAN_cost_recheck.md](PLAN_cost_recheck.md) (commit c15e7fe1, sonuçlardan önce). Araçlar `tools/cost_recheck.py` (aracın kendi kodu, yalnız taker gidiş-dönüş
0.002 → 0.001), `tools/cost_recheck_compare.py`; ham `raw/cost_recheck.json`. Taban (20 bps) bugünkü kod ve veriyle yeniden üretildi, karşılaştırma ona göre.

| tarama | kabul bayrağı | 20 bps'te geçen | 10 bps'te geçen | dirilen |
|---|---|---|---|---|
| playbook_study (K1–K8) | 8 | 1 (K4) | 1 (K4) | 0 |
| playbook2_wf | 5 | 0 | 0 | 0 |
| playbook_param_wf | 8 | 0 | 0 | 0 |
| intraday_atlas (taker ve maker 4 bps) | — | keşif 0 | keşif 0 | 0 |
| confluence_atlas | 60 | 0 | 0 | 0 |
| exit_policy_study | 2 | 1 (K2) | 1 (K2) | 0 |
| long_hold_study | 2 | 1 (K2) | 1 (K2) | 0 |
| liquidity_sweep | 3 | 0 | 0 | 0 |
| decision_frequency (kayıtlı brütten, 154 hücre) | — | — | en iyi dirilen hücre ~Sharpe 0.3 (OI 24 s ters) | kabul düzeyinde 0 |

**Hüküm (plan kuralı):** hiçbir kural dirilmedi. 20 bps varsayımı reddedilen kuralları öldürmedi; ölenler brüt olarak da zayıftı. Konu kapandı.

Yan not (maliyetle ilgisiz): bugünkü veriyle `playbook_study` K4 spot öncülü kırılım (81 işlem, +158 bps, t 2.34, q 0.08) her iki maliyette de geçiyor.
2026-10-12 orijinal koşuda geçmiyordu (veri yenilemesi / funding düzeltmesi kayması); `playbook_param_wf` K2 ise tersine artık geçmiyor. K4, kapatılan
spot-perp akış ailesine (C3D / SPOT_LED) yakın; incelenmiş veri, yeni kanıt değil.
