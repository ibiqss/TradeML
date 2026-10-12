# Playbook grubu 2 — sonuçlar (2026-10-12, keşif, kanıt değil)

Kurallar: HYPOTHESES.md (commit 34297952, sonuçtan önce). Araç `tools/playbook2_wf.py`; ham playbooks2.json. **Geçen: 0 / 5.**

| playbook | seçilen | eğitim n / bps | test n / bps / t | ızgara test medyanı | zamanlama null payı | sonuç |
|---|---|---|---|---:|---:|---|
| K9 K2 aynası (yükselişte kalabalık short) | uygun nokta yok: eğitimde en fazla 18 işlem; noktaların %79'u eğitimde pozitif | | | +56 | | çok seyrek |
| K10 funding-bağlam uyumlu genişleme | uygun nokta yok | | | −17 | | kaldı |
| K11 çeyrek saat açılış dengesizliği | (|z|≥2, M 16, trend yönünde, 12h) | 588 / +15 | 646 / −3 / −0.29 | −17 | 0.17 | kaldı |
| K12 ABD seansı öncesi trend devamı | (|m|≥1, TSMOM·d ≥ 0.25, 12 UTC, 11h) | 159 / +32 | 136 / −17 / −0.34 | −9 | 0.70 | kaldı |
| K14 funding ödemesi öncesi baskı | (|z|≥1, 4h önce, trend yönünde, +4h) | 193 / +32 | 339 / −11 / −1.31 | −21 | 0.34 | kaldı |

- K11 (arXiv 2607.09426 fikri) 5m mum çözünürlüğünde, 20 bps maliyetle ve bizim tanımımızla tutmadı; makale saniye düzeyinde açılış
  aktivitesi kullanıyor olabilir (tam metin okunamadı).
- K12 ve K14: eğitimdeki pozitiflik testte tersine döndü (ızgaranın test medyanı negatif) — seans/ödeme saati kalıbı kalıcı değil.
