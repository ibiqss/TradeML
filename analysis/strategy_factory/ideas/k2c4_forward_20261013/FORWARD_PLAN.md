# K2 + C4 forward kilit defteri — plan

> **v1 GERİ ÇEKİLDİ (2026-10-12, başlamadan önce).** Dış review: v1'in giriş üreticisi, tutma süresinin gelecek barları oluşmadan
> kararı listelemiyordu; karar ancak geç ve geriye tarihli görünebiliyordu. Ayrıca veri katmanında eskimiş değer taşıma ve
> USDT/USD'siz Coinbase primi düzeltildi (commit 490b9781). v1 etiketi `k2c4-forward-source-20261013` yalnız tarihçe içindir.
>
> **v2 (geçerli):** başlangıç **2026-10-14T00:00:00Z**; kod etiketi **k2c4-forward-source-v2-20261014**.
> Kararlar `tools/k2c4_core.decisions` ile (nedensel, gelecek bar gerekmez) üretilir ve ilk görüldükleri veri sonu zamanıyla
> `analysis/strategy_factory/ideas/k2c4_forward_20261013/decisions.jsonl` dosyasına **yalnız eklenerek** yazılır; sonuçlar yalnız bu
> günlükten `tools/k2c4_core.execute` ile hesaplanır (coin başına tek pozisyon K2+C4 ortak, yapısal stop, K2 168h, C4 72h).
> Çalıştırma:
> `python tools/k2c4_forward.py --snapshot data/snapshots/<yeni> --newdata data/snapshots/<yeni-newdata> --usdt data/snapshots/<usdtusd>`
> `  --log analysis/strategy_factory/ideas/k2c4_forward_20261013/decisions.jsonl --out analysis/strategy_factory/ideas/k2c4_forward_20261013/ledger_<tarih>.json`
> Karar kuralı ve erken durdurma aşağıdaki gibi (v2 için de geçerli); "kilit başlangıcı" 2026-10-14 okunur.

## v1 metni (tarihçe)

Durum: keşif adayı forward gözlemi. Kayıtlı deney değil (K2/C4 henüz yönetilen motorda kural programı değil);
`config/pipeline_freeze.json` değişmez — canlı sinyal, shadow çalışma zamanı veya emir yok.
Bu defter yalnız veri güncellendikçe kuralları yeniden hesaplar ve kilit başlangıcından sonraki girişleri kaydeder.

## Kilit
- Başlangıç: **2026-10-13T00:00:00Z**. Bu andan önceki hiçbir giriş forward kanıtı sayılmaz.
- Kod: git etiketi **k2c4-forward-source-20261013** (bu planla aynı commit). Defter yalnız bu etiketten
  (`git worktree add <dir> k2c4-forward-source-20261013`) çalıştırılır. Kural/parametre/kod değişikliği yeni aday sürümü ve
  yeni kilit başlangıcı gerektirir; bu defterin sonucunu değiştirmez.
- Kurallar: K2 = `tools/playbook_param_wf.py` K2 (0.5, 0.5, 12) SHORT, sabit 168 saat tutma; C4 = `tools/cvd_oi_wf.py` C4
  (1.5, 0.5, 0) iki yönlü, sabit 72 saat. İkisi de yapısal stop (girişteki son 24h ucu), 20 bps gidiş-dönüş, gerçek funding,
  coin başına tek açık K2/C4 pozisyonu (`tools/k2c4_forward.py`).

## Çalıştırma (her veri güncellemesinden sonra)
```
python scripts/refresh_market_data_snapshot.py --snapshot data/snapshots/<yeni> --seed-from <önceki> ...
python tools/fetch_new_data.py ...            # Coinbase / stablecoin / Deribit (K2 Coinbase primi kullanır)
python tools/k2c4_forward.py --snapshot data/snapshots/<yeni> --newdata data/snapshots/<yeni-newdata> \
       --out analysis/strategy_factory/ideas/k2c4_forward_20261013/ledger_<tarih>.json
```
Defter dosyaları silinmez; her güncelleme yeni dosya.

## Karar kuralı (önceden sabit)
- Ana karar: 30 tamamlanmış işlem ya da 2027-10-13, hangisi önce gelirse.
  GEÇTİ = tamamlanmış işlemlerin net ortalaması > 0 VE güne göre kümelenmiş tek yönlü t ≥ 1.645 VE aynı bağlamdan
  (K2: TSMOM ≤ −0.5 SHORT; C4: |TSMOM| ≥ 0.5, yön işaret(TSMOM)) aynı stop/süreyle rastgele girişlerin (2000 çekiliş,
  seed 20261012) gerçek ortalamaya ulaşma payı ≤ 0.10.
- Erken durdurma: ≥ 10 tamamlanmış işlemden sonra net ortalama ≤ −100 bps → DURDUR (aday kapanır).
- Ara bakış serbest; kural değişikliği yok. Sonuç ne olursa olsun raporlanır.

## Sonraki mühendislik (forward'ı beklemeden yapılabilir, kararı değiştirmez)
Motora yapısal stop + uzun tutma desteği, K2/C4'ü kural programı olarak tanımlama, kayıt ve kontroller; sunucu shadow'u
ancak bunlardan ve kullanıcının freeze kararından sonra.
