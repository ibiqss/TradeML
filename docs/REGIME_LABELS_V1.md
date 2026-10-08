# Rejim etiketleri v1 — araştırma başlangıç sözleşmesi

2026-10-05. Sabit, geçmişe dayalı fiyat bağlamı; strateji, öğrenen model,
kârlılık iddiası veya shadow izni değildir. Eşikler kâra bakılarak seçilmedi.
Üst süreç `RESEARCH_PROTOCOL.md`, taşıyıcı `MARKET_CONTEXT_V7.md`.

## Tanım

Her coin kendi kapanmış **1h** mumlarında hesaplanır. BTC'nin durumu piyasa
bağlamı olarak ayrıca taşınır; SOL/ETH'nin kendi durumunun yerine geçmez.

- Basit saatlik getiri: `close[t] / close[t-1] - 1`.
- Yön skoru: `(SMA24 / SMA168 - 1) / (std168(return, ddof=1) * sqrt(24))`.
- Yukarı koşulu: skor `>= 0.5` ve `SMA24[t] > SMA24[t-24]`.
- Aşağı koşulu: skor `<= -0.5` ve `SMA24[t] < SMA24[t-24]`.
- Aynı yön koşulu son **3 kapanmış mumun tamamında** doğruysa UP/DOWN;
  diğer durumda NEUTRAL_TRANSITION. Bu etiket “kesin yatay” demek değildir.
- Oynaklık: son 24 saatlik getirinin örneklem standart sapması.
- Oynaklık referansı: güncel değer hariç **önceki 720 adet** 24h oynaklığın
  ortalaması. Güncel/referans oranı `> 1.5` ise HIGH, değilse NORMAL.
- Bütün etiketler için **745 ardışık saatlik kapanış** gerekir. Warmup,
  eksik/bozuk/sıfır fiyat, saat kopması veya tanımsız oynaklık UNKNOWN'dur.
  UNKNOWN nötrle doldurulmaz ve işlem uygunluğu vermez.

| Kod | Etiket |
|---:|---|
| 0 | DOWN_NORMAL |
| 1 | DOWN_HIGH |
| 2 | NEUTRAL_TRANSITION_NORMAL |
| 3 | NEUTRAL_TRANSITION_HIGH |
| 4 | UP_NORMAL |
| 5 | UP_HIGH |
| null | UNKNOWN |

`direction_code`: -1/0/+1; `volatility_code`: 0/1. Bu kodlar kategori içindir,
kâr puanı veya sıralı kalite ölçüsü değildir. Ana tanım
`research/features/price_regime.py::contract()`; hash ve kaynak kodu yeni
kayıtta sabitlenir. Parametre değişimi yeni sürüm/kayıt ister, eski kimliği
ve sealed araştırmayı değiştirmez.

## Ham kaynaktan aynı hatta

V2 programın `fields` listesine alias eklenir. `context` örneği:

```json
{
  "btc_direction": {
    "input_kind": "price_regime_1h", "symbol": "BTC", "column": "direction_code",
    "max_age_seconds": 3600, "availability": "diagnostic", "diagnostic_delay_seconds": 0
  },
  "local_regime": {
    "input_kind": "price_regime_1h", "symbol": "SELF", "column": "regime_code",
    "max_age_seconds": 3600, "availability": "diagnostic", "diagnostic_delay_seconds": 0
  }
}
```

Bu örnek tarihsel teşhis içindir. Kaynak roster'ı `price_regime_1h` etiket
dosyası değil, ilgili coinlerin kayıtlı **`ohlcv_1h`/`close`** girdisidir.
Aynı ham kaynak için farklı receipt varsayımları reddedilir. Kaynak tarihçesi
ilk kararın en az 744 saat öncesini içermeli; aksi halde warmup bloke kalır.
Hazır `labels.parquet` araştırmayı okumaya yarar; yürütme kanıtına sokulamaz.

Önce BTC rejimi BTC'nin gerçek saatlik sırasıyla hesaplanır, sonra SOL/ETH
karar saatine as-of bağlanır. Alıcı coine taşınmış/tekrarlanmış BTC kapanışları
üstünde rolling hesaplamak aynı şey değildir ve bu tanım için kullanılmaz.

Derived `available_at`, 745 bağımlı kapanışın alınma saatlerinin maksimumudur;
yalnız son mumun saati değildir. Hash, tanımı ve tam bağımlı ham pencereyi bağlar.
Gelecekte alınan veri önceki kararları değiştiremez. Son alınmış bozuk durum
atlanarak eski olumlu etikete dönülmez. Yaş sınırı aşılırsa giriş bloke olur.

Gerçek collector proof yoksa `diagnostic` kalır. Nominal kapanış saati gerçek
receipt değildir. `observed` her bağımlı kaynak satırının gerçek SQLite
kanıtını gerektirir; eksik/kanıtsız kayıt PASS olmaz. Araştırma, runtime ve
forward aynı ham kaynak yolunu kullanır; yeni modül runtime source closure'a
dahildir. Eski paketler yeni kaynak hash'leriyle sessizce çalıştırılmaz.

Ayrı `research/validation/regime_reference.py` rolling hesabını yeniden
yapar; tam kategori maskesi ve as-of kararları karşılaştırılır. Calendar-block
MC etiketleri örneklemez: coinlerin ham fiyatları aynı bloklarla taşınır,
ilk blok için 744 saatlik mevcut kaynak warmup'ı alınır, etiketler sentetik
kesintisiz yolda yeniden hesaplanır. Kaynak warmup yoksa UNKNOWN kalır.
Bu yazılım yeteneği bir adayın WF/MC veya diğer kapılardan geçtiği anlamına gelmez.

## Başlangıç çıktısı ve kullanım sınırı

```text
python -m tools.prepare_regime_labels --as-of 2026-10-05T00:00:00Z --days 730 --output work/verification/regime_labels_20261005_v1
```

Araç mevcut BTC/ETH/SOL dosyalarını okur, ortak son kapanıştan geriye 730 günlük
kapsamı ve hash'leri hesap öncesi `manifest.json`a kaydeder. Yeni dizin ister;
üzerine yazmaz. Üç coinin saatlik etiketleri Parquet, sayımları JSON/Markdown'dur.
Kaynakların eskiliği raporlanır. İndirme, alpha araması, strateji backtest'i,
kampanya kaydı/seal veya sunucu işlemi yapmaz. Bu manifest deney kaydı yerine
geçmez; mekanizma denemeleri normal v2 register/claim sürecinden geçmelidir.

İlk araştırma, önceden yazılmış mekanizma hipotezini bu sabit etiketlerle
koşullandırır. Her coine/her rejime strateji zorunlu değildir. BTC/local
kombinasyonlarının hepsini otomatik tarayıp en iyi görüneni seçmek yoktur;
denenen kapsam ve seçim bütçesi kayda girer. OI/funding/akış ek bağlamdır;
bu v1 fiyat rejimi sözleşmesi onların veri kalitesini onaylamaz.

Regresyonlar: `tests/test_price_regime.py`; research/runtime/governance matrislerinde.
