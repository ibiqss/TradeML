# Likidite ve Kore primi CROWD için sert filtre — ön kayıt (2026-10-17, sonuçlardan önce)

Kullanıcı: yeni verileri CROWD'a ek filtre olarak dene. Yumuşak katmanlar (×1.5 / ×0.5) `PLAN_newdata3.md`'de; burada sert filtre: işlem
açılmaz (×0). Araç `tools/hard_filters.py`; özellikler `tools/newdata3_edge.py` ile aynı. M = P3 limit emirli CROWD. Filtreli kitap M'nin seçim
oynaklığına ölçeklenir (atlanan işlemler maruziyeti düşürdüğü için aynı riskte karşılaştırılır).
- ALIGN_LIQ13 / ALIGN_LIQ4: CROWD işlemi yalnız işaret(ΔNL_L) ile aynı yöndeyse açılır.
- VETO_LIQ13 / VETO_LIQ4: z(ΔNL_L) (90 günlük) işlem yönüne ters ve |z| > 1 ise işlem açılmaz.
- ALIGN_KP: short yalnız z(KP) > 0, long yalnız z(KP) < 0 iken.
- VETO_KP: short iken z(KP) < −1 ya da long iken z(KP) > +1 ise işlem açılmaz.
Kabul: seçim Sharpe ≥ M + 0.05, son 11 ay ≥ M + 0.05, seçimin iki yarısında M'nin o yarıdaki değerinden düşük değil; ayrıca atlanan işlem payı raporlanır.
