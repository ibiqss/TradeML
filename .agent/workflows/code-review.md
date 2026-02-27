---
description: Commit edilmemiş değişikliklerin güvenlik ve kalite incelemesi. Hardcoded secret, mutation pattern, bot safety ve kod kalitesi kontrolleri.
---

# /code-review — Kod İnceleme Workflow

Commit öncesi kapsamlı güvenlik ve kalite kontrolü. **Her büyük değişiklikten önce çalıştır.**

---

## Adım 1: Değişen Dosyaları Listele

```powershell
git diff --name-only
git diff --staged --name-only
```

Değişen her dosyayı `view_file` ile TAMAMEN oku. Outline yetmez.

---

## Adım 2: Güvenlik Kontrolleri (KRİTİK)

Her değişen dosyada:
- [ ] Hardcoded credentials, API anahtarı, token var mı? → ❌ ENGELLE
- [ ] `.env` sızdırılmış mı? `.gitignore`'da mı? → ❌ ENGELLE
- [ ] Kullanıcı/dış input validate edilmeden işleniyor mu? → ❌ ENGELLE
- [ ] `print(secret)` veya `logger.info(api_key)` gibi sızıntılar? → ❌ ENGELLE

---

## Adım 3: Trading-Specific Kontroller (KRİTİK)

**Position Sizing:**
- [ ] `risk_amount / sl_distance` — leverage bölmesi YOK mu?
- [ ] `min_notional` check var mı?

**SL Güvenliği (place-before-cancel garantisi):**
- [ ] Yeni SL place edilmeden eski SL cancel edilmiyor mu?
- [ ] SL fail → emergency market close var mı?
- [ ] Partial close sonrası remaining_size için yeni SL doğru boyutta mı?

**Order Execution:**
- [ ] Market order: 3x retry + exponential backoff var mı?
- [ ] SL/TP order: 2x retry var mı?
- [ ] Non-retryable error classification var mı? (`_is_retryable`)

**PnL & State:**
- [ ] Exchange-side close (SL/TP hit) → PnL kaydediliyor mu?
- [ ] `register_close_exposure()` çağrılıyor mu?
- [ ] `cancel_all_open_orders()` trade kapanışında çağrılıyor mu?

**Backtest Paritesi:**
- [ ] Yeni exit parametresi → Position dataclass'a eklendi mi?
- [ ] Yeni exit parametresi → indicator_combo.py metadata'ya eklendi mi?
- [ ] Yeni exit parametresi → entry_engine.py Position'a yazıyor mu?
- [ ] Yeni exit parametresi → exit_engine.py önce Position'dan okuyor, yoksa config default mu?
- [ ] Lookahead bias yok mu? (gelecek bar verisi kullanımı)

**Immutability:**
- [ ] DataFrame'lerde `.copy()` var mı?
- [ ] Position güncelleme → `dataclasses.replace()` ile mi?
- [ ] `frozen=True` dataclass'larda mutasyon denenmiyor mu?

**Timezone:**
- [ ] `datetime.now()` yerine `datetime.now(timezone.utc)` kullanılıyor mu?
- [ ] `from datetime import datetime, timezone` import var mı?

---

## Adım 4: Kod Kalitesi Kontrolleri (YÜKSEK)

- [ ] Fonksiyon 50 satırdan uzun mu? → parçala
- [ ] Dosya 800 satırdan uzun mu? → böl
- [ ] 4'ten fazla iç içe nesting var mı?
- [ ] `except:` veya `except Exception: pass` (sessiz yutma) var mı?
- [ ] `print()` debug ifadesi var mı? (production'da `logger.debug` olmalı)
- [ ] TODO/FIXME yorum var mı? (blocker ise issue aç)
- [ ] Type annotation eksik mi? (public fonksiyonlarda zorunlu)
- [ ] Dead code referansı var mı? (`breakeven`, `early_exit`, `ml_rules` gibi kaldırılmışlara)

---

## Adım 5: Testleri Çalıştır

```powershell
python -m pytest tests/ -q --tb=short
```

❌ Herhangi bir fail → commit etme, önce düzelt.

---

## Adım 6: Rapor & Karar

```
📋 Code Review Raporu
======================
CRITICAL: X bulgu
HIGH:     X bulgu
MEDIUM:   X bulgu
LOW:      X bulgu

Karar: ✅ ONAY / ❌ BLOCKER VAR
```

- **CRITICAL / HIGH** → Commit'i engelle, önce düzelt
- **MEDIUM / LOW** → Onay ver, teknik borç olarak logla

> ⚠️ Güvenlik açığı veya korumasız pozisyon riski → ASLA onaylama!