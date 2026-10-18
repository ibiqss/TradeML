# Piyasa hikâyeleri — günlük pencere, haftalık tutma (2026-10-18, sonuçlardan önce)

Kullanıcı: "Daha uzun vadeye (haftalık ölçek) hiç bakmadık." Gerekçe: bu ölçekte hızlı oyuncularla rekabet yok; CROWD ve K2 de günlük–haftalık ölçekte
çalışıyor. 4 saatlik (0/8) ve 1 saatlik (0/16) sonuçlar görüldükten sonra yazıldı.
Tercüman `tools/market_story.py` w = 24: her gün 00:00 UTC'de son 24 saatin penceresi (getiri z, OI kontrat değişimi z, agresör payı z, hacim oranı),
bağlam aynı. Hikâye tanımları `PLAN_market_story.md` ile aynı; pencere sayıları: "önceki" = 14 pencere (2 hafta), "son" = 7 pencere (1 hafta),
kapanış(t−12) → kapanış(t−14). Tutma 168 saat (1 hafta); S3 72 saat. Muhasebe aynı (taker 10 bps/taraf + funding; kararlar betadan bağımsız ölçüldüğü için
maliyet farkı rastgele girişle karşılaştırmayı etkilemez). Şans testi: aynı coin / aynı ay / aynı yön rastgele 00:00 girişi (300). Kabul kuralları aynı,
Holm 8 test üzerinden; önce yalnız seçim, son 11 ay sonra bir kez. Not: günlükte olaylar seyrek olacak; < 30 işlem "yetersiz örnek".
