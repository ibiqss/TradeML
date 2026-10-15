# CROWD_MA200 akıllı çıkışlar: işlem gerekçesi bozulunca çık — ön kayıt (2026-10-15, sonuçlardan önce)

Kullanıcı hedefi: risk seviyesini değil, zararlı pozisyonları erken keserek Sharpe'ı artırmak. Fiyat stopları (sabit, daralan, merdiven) kazananları da
kestiği için reddedildi. Burada çıkışlar fiyata değil işlemin gerekçesine (kalabalığın haklı çıkıp çıkmadığına) bakar.
Araç `tools/crowd_smart_exits.py`. Motor: günlük 00:00 karar, coin başına 1/3, taker 10 bps/taraf, funding; BTC/ETH/SOL; 2022-03 → 2026-10-14.
Bağlam crowd_context_all.ctx_frame tanımları; kalabalık yönü cd = −işlem tarafı.

## Kurallar
Yalnız açık bir işlemin 2. gününden itibaren (işlem = aynı yönde kesintisiz pozisyon), o günün 00:00 kararında koşul doğruysa o gün pozisyon
FLAT (0) ya da HALF (×0.5); ertesi gün koşul kalkarsa normal boyuta dönülür. Eşikler yalnız geçmiş 365 günün yüzdeliğiyle (nedensel).
- X1 kalabalık kazanıyor: ret_72h × cd > 0 VE oi_72h_z > 0 (fiyat kalabalık yönüne gitti ve OI arttı).
- X2 kalabalık daha aşırı: z24 × cd − giriş günündeki z24 × cd > 0.5.
- X3 akış kalabalıkla: (taker_buy_24h − 0.5) × cd yüzdeliği ≥ 2/3.
- X4 funding kalabalıkla: funding_z × cd yüzdeliği ≥ 2/3.
- X5 hacim düşük: volume_z yüzdeliği ≤ 1/3.
- X6 yaygınlık düşük: diğer 15 coinde kalabalık yönünde aşırı olanların oranının yüzdeliği ≤ 1/3 (16 coin evreni, crowd_context_all).
## Değerlendirme ve karar
Doğal ölçek; Sharpe tüm dönem / 2022-03 → 2025-10 / son 11 ay; yıllık getiri, en büyük düşüş; işlem bazında ortalama kayıp, en kötü işlem; koşulun
tetiklendiği günlerin, tetiklenmeseydi ortalama getirisi (bps) — çıkışın kaçırdığı ya da kurtardığı.
Kabul: 2022-03 → 2025-10 Sharpe stopsuzdan ≥ +0.05 VE son 11 ay Sharpe ≥ stopsuz − 0.1 VE ortalama kayıp küçülüyor. 12 test (6 × 2 mod) → kabul
edenler ayrıca birlikte (en fazla 3) denenir; birleşim betimleyicidir.
