# Kaldıraç yönetimi katmanları — plan (2026-10-13, sonuç hesaplanmadan)

Taban: EW sepet (tools/crowd_basket.py kolları A CROWD_MA200, B TOP_FOLLOW, C TREND_LONG; günlük getiri). Kullanıcı: kaldıraçla
kazancı artırıp kayıpları kısma yolları. Araç `tools/leverage_overlay.py`. Keşif seviyesi.

Kaldıraç L_t, t gününün getirisine uygulanır ve yalnız t−1 sonuna kadarki sepet getirileriyle belirlenir (nedensel). L değişiminde maliyet
|ΔL| × 0.55 (1x sepetin ortalama brüt maruziyeti) × 10 bps. Her katman, seçim döneminde (2023-03-01 → 2025-10-31) ortalama L = 3 olacak
şekilde tek bir ölçek çarpanıyla kalibre edilir (yalnız seçim verisiyle); L en çok 6.
Karşılaştırma: SABİT 3x.

Katmanlar (ızgara):
- VT (portföy oynaklık hedefi): L ∝ 1 / (son N günlük sepet oynaklığı), N ∈ {10, 20, 60}.
- DD (düşüş freni): L = 3 × clip(1 − DD_t / D, 0.25, 1), DD_t = katmanlı eğrinin zirveden düşüşü, D ∈ {0.15, 0.25, 0.35}.
- EC (sermaye eğrisi filtresi): sepet 1x eğrisi kendi M günlük ortalamasının altındaysa L yarıya, M ∈ {20, 50, 100}.
- VT+DD: VT (N = 20) ile DD (D = 0.25) çarpımı.
Seçim: seçim dönemi Calmar (yıllık getiri / |maks DD|); en yüksek. Test 2025-11-01 → 2026-10-11 dokunulmadan; son 3 ay ayrıca.
Raporlanır: toplam, yıllık, Sharpe, maks DD, en kötü gün, en kötü ay, Calmar, ortalama ve en yüksek L.


**Durum (2026-10-13): koşturulmadı.** Kullanıcı kaldıraç/risk katmanı değil strateji içi iyileştirme istedi; bu plan uygulanmadı.
