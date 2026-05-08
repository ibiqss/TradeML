# TradeBOTU — Yapısal İyileştirme Implement Planı (v1)

Tarih: 2026-03-06
Durum: **Başlatıldı**

## Hedef
- R&D (ml/analysis) ile production live trading katmanını net ayırmak
- Strateji artifact yaşam döngüsünü standardize etmek
- Promotion/rollback süreçlerini script tabanlı ve izlenebilir hale getirmek
- Test/CI düzenini katmanlara ayırmak

---

## Faz 1 — Mimari Sınırlar ve Envanter (Başladı)

### Yapılacaklar
1. Mevcut klasör sorumluluklarını net dokümante et
2. Katman sınırlarını yazılı hale getir (import policy)
3. Refactor backlog’u fazlandır

### Uygulananlar
- [x] `analysis/project_architecture_v1.md` oluşturuldu
- [x] Bu plan dosyası oluşturuldu

### Çıktı
- Her klasörün görevi belli
- Sonraki fazlar için teknik borç listesi hazır

---

## Faz 2 — Artifact Contract ve Run Standardı (Başlatıldı)

### Yapılacaklar
1. Run artifact schema tanımla (manifest/metrics/gate)
2. Run dizini doğrulama scripti ekle
3. Pipeline çıktılarında tek tip isimlendirme standardı

### Uygulananlar
- [x] `analysis/run_artifact_contract_v1.json` eklendi
- [x] `scripts/validate_run_artifacts.py` eklendi

### Çıktı
- Her run üretilebilir/karşılaştırılabilir/audit edilebilir olacak

---

## Faz 3 — Strategy Lifecycle (candidate -> approved -> active)

### Yapılacaklar
1. Promotion scripti
2. Rollback scripti
3. Audit log

### İlk adım (başlatma)
- [ ] Klasör standardı: `strategies/candidates`, `strategies/approved`, `strategies/active`
- [ ] `scripts/promote_strategy.py`
- [ ] `scripts/rollback_strategy.py`

---

## Faz 4 — Test ve CI Ayrıştırma (Tamamlandı - V1)

### Yapılacaklar
1. tests katmanlarını ayır: unit/integration/e2e
2. Pipeline smoke test
3. Live core regression set

### Uygulananlar
- [x] Test katmanı yürütme matrisi: `scripts/run_test_matrix.ps1`
- [x] CI matrisi: `.github/workflows/ci.yml` (unit + integration)
- [x] `pytest.ini` marker standardı eklendi

---

## Faz 5 — Operasyon Sertleştirme (Tamamlandı - V1)

### Yapılacaklar
1. Tek komut health check
2. Deploy preflight sertleştirme
3. Dashboard’da artifact/run görünürlüğü

### Uygulananlar
- [x] Ops healthcheck scripti: `scripts/ops_healthcheck.py`
- [x] Tek komut quality gates: `scripts/run_quality_gates.ps1`
- [x] Pipeline artifact doğrulama kalite gate zincirine bağlandı

---

## Not
Bu plan "big bang" değil, artımlı ilerleyecek. Her fazda önce minimum güvenli çekirdek kurulacak, sonra kapsam genişletilecek.
