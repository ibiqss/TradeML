# Red defteri — ön kayıt (2026-10-23, yeniden değerlendirme sonuçlarından önce)

Kullanıcı: "Sistem hâlâ yanlış çıkarabiliyor, %100 değil." Amaç: 2026-10-09 … 10-19 arasındaki bütün çalışmaların adaylarını tek tabloda toplamak
ve düzeltilmiş sistemle (gerçek ücret, funding düzeltmesi, kapı denetimi) kararı değişebilecek olanları yeniden ölçmek.

## R1 — katalog (`ledger.md`)
Her RESULTS dosyasındaki her aday: çalışma, aday, aile (G1 tek başına / G2 işlem kuralı / G3 katman / G4 portföy / G5 16 ay), eski karar,
ana sayılar (seçim, yarılar, test, şans p, Holm), kullanılan maliyet, hangi koşulda elendiği / kabul edildiği.
Değişme riski bayrakları:
- MALİYET: taraf başı ≥ 10 bps kullanılmış ve eleme "net > 0" ya da seviye koşulundan (rastgele giriş testi maliyetten bağımsız olduğu için yalnız bu
  koşullar maliyetle değişir).
- KAPI: G1 / G2'de elenmiş ama şans p ≤ 0.10 ve yarılar / test ≥ 0 (yeni PAPER-İZLEME adayı olabilir).
- KATMAN-YP: G3 / G5'te kabul edilmiş (yanlış pozitif riski; eşleştirilmiş bootstrap gerekir).
- YÖN: tek yönlü sinyal, rastgele giriş kontrolü yapılmamış.

## R2 — yeniden ölçüm (yalnız bayraklılar)
- MALİYET: gerçek ücret (taker 4.5 bps + 1 bps kayma = 5.5 bps/taraf; limit 1.8) ile işlem başı net ve aynı şans testi yeniden.
- KAPI / YÖN: ölçekli kural (RESEARCH_PROTOCOL 2026-10-23): tüm dönem p ≤ 0.10, BH q = 0.20, dönemler ≥ 0, tek yönlüde rastgele giriş p ≤ 0.10.
- KATMAN-YP: eşleştirilmiş blok bootstrap, P(kazanç ≤ 0) ≤ 0.10 ve dönemler ≥ 0.
Karar: yeni kuralları geçen = PAPER-İZLEME önerisi (kullanıcı onayıyla paper'a); geçemeyen kabul = "kanıt zayıf"a iner. Sonradan bakılmış
varyantlar etiketli kalır ve en fazla PAPER-İZLEME olur.
