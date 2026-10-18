# IN_LONG boğa bacağı — sağlamlık kontrolü (2026-10-18, bu kontrolün sonuçlarından önce)

Bağlam: `PLAN_dealer_gamma.md` ekinde post-hoc olarak IN_LONG (MACRO, 72 s) üçlüde TREND_LONG yerine konunca üçlü seçim 2.16 → 2.34, son 11 ay 1.78 → 2.25
çıktı. MACRO/72 s money_flow'un 24 varyantı içinde en iyisiydi → seçim yanlılığı riski. Araç `tools/in_long_robust.py`.

Kontrol: IN_LONG'un diğer bağlam/tutma varyantları (BASE, TREND, MACRO × 24 s, 72 s; 6 varyant) aynı şekilde üçlünün boğa bacağı olarak.
Paper adayı sayılma koşulu (hepsi): BASE/72 s ve TREND/72 s de üçlüyü TREND_LONG'lu üçlüye göre seçimde ≥ +0.05 ve son 11 ayda ≥ iyileştiriyor;
6 varyantın en az 4'ünde seçim iyileşmesi > 0; MACRO/72 s'nin yıllık Sharpe'ı 2022–2026 her yıl TREND_LONG'lu üçlüden en çok 0.5 düşük.
Ayrıca: bacağın piyasada kalma oranı, yıllık katkı, IN_LONG + TREND_LONG eşit risk. Kanıt değil: kural daha önce görülmüş; yalnız paper/forward adayı.
