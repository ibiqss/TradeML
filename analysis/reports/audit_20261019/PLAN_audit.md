# Sistem denetimi planı (2026-10-19)

Kullanıcı: "Tek adımda değil; review etmediğin yerler var, topluca düzeltelim, plan yaparak ilerle."
Amaç: para yolu (paper → canlı) ve araştırma sisteminin her katmanını sırayla incelemek, bulguları kayda geçirmek, düzeltmeleri testle kilitlemek.
Kural: her faz sonunda bulgu listesi + düzeltmeler + yeni testler commit edilir; sunucu / canlı değişiklikleri faz sonunda topluca, ne değiştiği yazılarak
dağıtılır. Kullanıcı kararı gereken konular (silme, canlıya geçiş, anahtarlar) yalnız listelenir, yapılmaz.

| faz | alan | inceleme | çıktı |
|---|---|---|---|
| F0 | Harita | Sunucuda ve yerelde ne çalışıyor; hangi dosya hangi bacağı üretiyor; bağımlılıklar | sistem haritası (bu dosyaya ek) |
| F1 | Veri bütünlüğü | Üretim bacaklarının bütün girdileri (1h/5m mum, OI, funding, L/S oranları, spot, Coinbase, USDT/USD): sıfır / negatif, boşluk, tekrar, bayat değer, aykırı, zaman damgası kuralları | veri doğrulama aracı + testi; bulunan sorunların düzeltmesi |
| F2 | Araştırma motorları | crowd_context_all, crowd_variants (rejim, z24), crowd_stack_robust.Lab, crowd_economics (limit emir dolum modeli dahil), k2c4_core.execute (stop dolumu, çakışma, PENDING), k2c4_reeval.daily_mtm, maker_execution pencereleri | nedensellik / muhasebe testleri (başladı: test_money_path_causality) |
| F3 | Paper çalışma ortamı | crowd_paper, crowd_paper_legs (A/B/F), crowd_paper_ext (C/D/E), k2c4_paper (depo, özellikler, kararlar, trend, portföy satırları), systemd birimleri, Telegram, durum dosyaları: araştırmayla parite, ağ / eksik veri / yeniden başlatma davranışı, tekrar çalıştırma güvenliği | parite testleri + hata düzeltmeleri + sunucu dağıtımı (OI düzeltmesi dahil) |
| F4 | Canlı yürütücü | crowd_live: hedef boyut, lot yuvarlama, emir türleri, stop, mutabakat, güvenlik kilitleri, modlar; eksikler (F1, K2C4 yok) | bulgu listesi + testler; F1 / K2C4 için tasarım notu |
| F5 | Yöntem | Kabul kuralları (güç analizi yapıldı), üç kademeli karar, maliyet modeli birliği, RESEARCH_PROTOCOL güncelliği; kıl payı elenen adayların research_core ile yeniden değerlendirilmesi | protokol güncellemesi + yeniden değerlendirme raporu |
| F6 | Depo düzeni | 316 araç (ölü kod kataloğu), eski test matrisi (yeni testler eklenecek), git'te silinmiş 232 arşiv dosyası (karar kullanıcıda), belgeler (CLAUDE.md, INDEX) | katalog + test matrisi güncellemesi; silme yok |
| F7 | Operasyon | Sunucu izleme ve uyarılar, disk / saklama (likidasyon toplayıcısı 400 gün), durum yedekleri, saat / zaman dilimi, zaman aşımı | bulgu listesi + düzeltmeler |

Sıra: F0 → F1 → F2 → F3 → F4 → F5 → F6 → F7 (para yolunu etkileyenler önce). Her faz `RESULTS_audit.md`'ye eklenir.

## Ek (2026-10-23): henüz denetlenmeyen alanlar ve mimari riskler
Kullanıcı: "Kontrol etmediğimiz kısımlara da bakmamız gerekiyor; mimari yönden sıkıntılı olabilecek kısımları özetle."

| # | alan | neden önemli | faz |
|---|---|---|---|
| U1 | money_flow (IN_LONG), market_story, liquidations_edge özellik hesapları | IN_LONG paper adayı; nedensellik ve parite testi yok | F2b |
| U2 | Limit emir dolum modeli (fiyat 1 bp geçerse doldu) | Gerçek dolumla hiç karşılaştırılmadı (canlı kuru modda); CROWD kârının bir kısmı bu varsayımda | F4 (testnet) |
| U3 | crowd_live yürütücüsü: paper ↔ canlı paritesi, F1 / K2C4 / TREND desteği, kill-switch sermaye tanımı, stopun 60 dk'lık boşluğu | Değerlendirilen portföy ≠ canlıya gidecek strateji | F4 |
| U4 | CROWD paper'ın saf Python yeniden yazımı ↔ araştırma (pandas) | Paritesi kurulumda bir kez araçla ölçüldü, testte yok | F3b |
| U5 | API verisi (paper) ↔ Binance Vision arşivi (araştırma) | İki ayrı veri yolu; L/S oranı zaman damgası farkı bulunmuştu (create_time + 5 dk) | F3b |
| U6 | Test matrisi (`run_test_matrix.ps1`) | Eski boru hattını test ediyor; CROWD / K2C4 / paper / canlı testleri hiçbir takımda yok | F6 |
| U7 | İki mimari yan yana: CLAUDE.md'deki ResearchRun → manifest → shadow_bundle zinciri ve fiilen çalışan tools/ betikleri | Çalışan paper / canlı bu zincirin ve hash / manifest kurallarının dışında | F6 |
| U8 | Sunucu durumu: yedek yok, JSON dosyaları, sağlık kontrolü kapalı, disk kaynağı bilinmiyor | Durum kaybı = paper geçmişi kaybı | F7 |
| U9 | 321 araç, kopyalanmış mantık (eski çalışmalarda kendi Sharpe / maliyet / dönem kodu) | Eski sonuçlar research_core ile kıyaslanamaz | F6 + red defteri |
