# K2/C4 yeniden ölçüm — değerlendirme planı (2026-10-12, review sonrası, sonuç hesaplanmadan)

Amaç: review'daki hatalar düzeltildikten sonra K2/C4'ün ne kaldığını ölçmek. Kurallar ve parametreler DEĞİŞMEZ (K2: 0.5/0.5/W12;
C4: 1.5/0.5/0/W12); yalnız veri ve yürütme düzeltilir:
- veri: `known()` eskime sınırı 2 saat, Coinbase primi USDT/USD düzeltmeli (commit 490b9781);
- karar/yürütme: `tools/k2c4_core.py` tek karar üretici (gelecek bar gerekmez) + tek yürütme (coin başına tek pozisyon K2+C4 ortak,
  yapısal stop, K2 72h ve 168h, C4 72h, 20 bps, funding). Araç: `tools/k2c4_reeval.py`.

Raporlanacaklar (geçme şartı değil, betimleme; K2/C4 bu veri üzerinde zaten seçildi):
1. Playbook × dönem (eğitim 2022-03 → 2024-07, test 2024-07 → 2026-10) × coin: işlem, net bps, kazanma, yıllar.
2. Eski araştırma simülasyonu ile fark (aynı dönem, işlem sayısı ve ortalama).
3. Belirsizlik: günlük MTM portföy getirisi (işlem başı 0.25 özsermaye) üzerinden Newey-West t (gecikme = 14 gün) ve
   7 günlük takvim bloklarına göre kümelenmiş işlem t'si.
4. Cüzdan düzeyinde rastgele null: test döneminde aynı bağlamdan (K2: TSMOM ≤ −0.5 SHORT; C4: |TSMOM| ≥ 0.5, yön işaret(TSMOM))
   coin ve yön başına gerçek karar sayısı kadar rastgele karar saati çekilir, aynı `execute()` (coin başına tek pozisyon, aynı stop/süre)
   ile yürütülür; 1000 çekiliş (seed 20261012); gerçek toplam net getiriye ulaşan pay.
5. Deflated Sharpe: test dönemi günlük portföy Sharpe'ı için, deneme sayısı N ∈ {100, 500, 2000} varsayımıyla beklenen en yüksek
   null Sharpe ve DSR (Bailey & López de Prado 2014, çarpıklık/basıklık düzeltmeli).
