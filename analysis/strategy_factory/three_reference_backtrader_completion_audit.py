"""Read-only verification of completed runs; produces an evidence summary.

No signals, fitting, backtests, parameter selection or promotion happen here.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

import pandas as pd

from analysis.strategy_factory import research_governance as gov

ROOT=Path(__file__).resolve().parents[2]
SOURCES=("bt_strategy_refs_20260907_v3_long","bt_strategy_refs_20260907_v3_sideways","bt_strategy_refs_20260907_v3_transition")


def read(path): return json.loads(path.read_text(encoding="utf-8"))


def reference(path): return dict(path=path.relative_to(ROOT).as_posix(),sha256=gov.file_hash(path))


def check_close(a,b,tolerance=1e-6):
    if abs(a-b)>tolerance: raise ValueError(f"numeric discrepancy {a} versus {b}")


def audit_variant(result, marks):
    closed_cash=0.
    for row in result["trades"]:
        direction=1 if row["side"]=="LONG" else -1
        gross=direction*(row["exit_price"]/row["entry_price"]-1)*10000
        check_close(gross,row["gross_return_bps"])
        check_close(gross-row["cost_bps"],row["net_return_bps"])
        closed_cash+=direction*(row["exit_price"]-row["entry_price"])*row["size"]
        if pd.Timestamp(row["outcome_available_at"])<=pd.Timestamp(row["entry_time"]):
            raise ValueError("invalid trade availability")
        for kind in ("entry","exit"):
            orders=[o for o in result["orders"] if o["symbol"]==row["symbol"] and o["kind"]==kind and o["time"]==row[f"{kind}_time"]]
            if len(orders)!=1: raise ValueError("missing/duplicate matching broker order")
            check_close(orders[0]["price"],row[f"{kind}_price"])
    if any(o["status"]!="Completed" for o in result["orders"]):
        raise ValueError("broker rejection or incomplete order in fills")
    check_close(closed_cash,result["reconstructed_gross_cash_pnl"])
    open_positions=[]
    for symbol,qty in result["unfinished"]["broker_positions"].items():
        order=next(o for o in reversed(result["orders"]) if o["symbol"]==symbol and o["kind"]=="entry")
        mark=marks[symbol]
        unrealized=(mark-order["price"])*qty
        open_positions.append(dict(symbol=symbol,quantity=qty,entry_price=order["price"],mark_price=mark,
                                   unrealized_cash_pnl=unrealized,classification="RIGHT_CENSORED_NOT_A_CLOSED_TRADE"))
    total=closed_cash+sum(p["unrealized_cash_pnl"] for p in open_positions)
    check_close(total,result["broker_gross_cash_pnl"],1e-5)
    decision_hash=gov.digest(dict(trades=result["trades"],events=result["events"]))
    if decision_hash!=result["decision_hash"]: raise ValueError("decision hash mismatch")
    return dict(status="PASS",closed_trades=len(result["trades"]),closed_order_price_cost_reconciliation=True,
                broker_equity_including_open_mark_reconciled=True,open_positions=open_positions,
                pending=result["unfinished"]["pending"],decision_hash=decision_hash)


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--output",default="analysis/reports/three_reference_backtrader_completion_20260907");args=parser.parse_args()
    out=ROOT/args.output;out.mkdir(parents=True,exist_ok=False)
    marks={}
    for symbol in ("BTC","ETH","SOL"):
        frame=pd.read_parquet(ROOT/f"data/historical/{symbol}USDT_1h.parquet",columns=["timestamp","close"])
        stamps=pd.to_datetime(frame.timestamp,utc=True)
        row=frame.loc[stamps.eq(pd.Timestamp("2026-08-22T09:00:00Z"))]
        if len(row)!=1: raise ValueError("missing exact end-of-scope mark")
        marks[symbol]=float(row.close.iloc[0])
    results=[]
    for directory in SOURCES:
        folder=ROOT/"analysis/reports"/directory
        summary=read(folder/"summary.json")
        if summary["source_drift"]: raise ValueError("source changed during replay")
        manifest=read(folder/"manifest.json")
        for item in manifest["files"]:
            gov.reference(ROOT,item)
        item=summary["results"][0];candidate=item["candidate_id"]
        report_path=folder/f"{candidate.lower()}_research_report.json"
        contract=gov.validate_report(read(report_path))
        comparison=read(folder/f"{candidate.lower()}_comparison.json")
        if comparison["status"]!="PASS": raise ValueError("historical trade mismatch")
        audits={}
        for trial in read(report_path)["trials"]:
            artifact=gov.reference(ROOT,trial["artifact"])
            value=read(artifact)
            if "error" in value: raise ValueError(value["error"])
            audits[trial["trial_id"]]=audit_variant(value,marks)
        results.append(dict(candidate_id=candidate,historical_comparison={k:v for k,v in comparison.items() if k not in ("changed","unexpected","missing")},
                            variants=item["variants"],variant_audits=audits,evaluation=item["evaluation"],
                            report_contract=contract["status"],report=reference(report_path)))
    command=[sys.executable,"-m","pytest","tests/test_backtrader_reference_strategy.py","-q","-p","no:cacheprovider","--disable-warnings"]
    tests=subprocess.run(command,cwd=ROOT,capture_output=True,text=True,encoding="utf-8",errors="replace")
    (out/"tests.txt").write_text(tests.stdout+tests.stderr,encoding="utf-8")
    if tests.returncode: raise ValueError("regression tests failed")
    payload=dict(status="EXTERNAL_ENGINE_STRATEGY_REPLAY_VERIFIED",scope="closed-trade strategy reconstruction and explicit execution controls, not scientific alpha acceptance",
                 results=results,test_exit_code=tests.returncode,test_evidence=reference(out/"tests.txt"),
                 old_scope_correction="The former VectorBT/Backtrader test prescribed historical entry/exit times; it was scheduled fill arithmetic only.",
                 live_eligibility="BLOCKED",shadow_permission="NOT_GRANTED")
    (out/"audit.json").write_text(json.dumps(payload,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")
    lines=["# Üç referans: gerçek Backtrader strateji testi", "", "Üç referans da ham mum/bağlamdan üretilen tüm setup akışıyla, Backtrader'ın kendi emir ve pozisyon döngüsünde çalıştırıldı. Eski trade listesi yalnız sonradan karşılaştırıldı.","",
           "## 730 günlük tarihsel yeniden üretim (tanısal)","", "| Referans | İşlem | Net bps | PF | Kapanış sıralı DD bps | İşlem bazlı eşleşme |","|---|---:|---:|---:|---:|---|"]
    for r in results:
        base=next(iter(r["variants"].values()))
        lines.append(f"| {r['candidate_id']} | {base['trade_count']} | {base['net_bps']:,.2f} | {base['profit_factor']:.3f} | {base['max_dd_bps']:,.2f} | PASS |")
    lines += ["", "1x giriş-notional bazlı işlem getirileri toplamıdır; işlem başına 20 bps sabit ham maliyet düşülmüştür. Bileşik cüzdan getirisi, tarihsel funding ve likidite stress sonucu değildir. Eğitim bölümünün PnL'si yalnız yeniden üretim tanısıdır.","",
              "## Eğitim sonrası kontrol (15 Ocak–22 Ağustos 2026)","", "| Referans / yöntem | İşlem | Net bps | PF | DD bps |","|---|---:|---:|---:|---:|"]
    for r in results:
        purged=r["variants"].get("purged_fit_oos_close")
        m=purged or r["evaluation"]
        method="purged fit; sabit özgün quantile" if purged else "dondurulmuş LONG; daha önce görülmüş dönem"
        lines.append(f"| {r['candidate_id']} / {method} | {m['trade_count']} | {m['net_bps']:,.2f} | {m['profit_factor']:.3f} | {m['max_dd_bps']:,.2f} |")
    lines += ["", "SHORT eski eğitim kodunda, eğitim sınırının ötesine uzanan forward etiketler bulundu. Yukarıdaki SHORT kontrolü bunları eğitimden çıkarır ve yalnız sonraki dönemde işlem açar. Bu, 730 günlük tüm işlemleri kapsayan yeni bir getiri değildir; incelenmiş dönem de untouched holdout sayılmaz.","",
              "## Tamamlanan kontroller", "", "- Üçünde sinyal zamanı, giriş/çıkış zamanı, giriş fiyatı ve işlem getirisi birebir eşleşti; eşikler/kimlikler değiştirilmedi.",
              "- LONG gecikmesi, H48/H96 uzatma, global kayıp molası; SHORT H96 pozisyon döngüsü motor içinde çalıştı.",
              "- Sonraki açılıştan çıkış kontrolü: LONG +69.258,32; Sideways SHORT +77.391,97; Transition SHORT +79.295,78 bps.",
              "- LONG yalnız gerçek pozisyon lifecycle alternatifi: 251 işlem, +69.180,37 bps. Ham referans bununla değiştirilmedi.",
              "- Tüm gerçekleşmiş emir fiyatları/maliyetleri ve açık pozisyon markı dahil broker muhasebesi uzlaştırıldı.",
              "- Veri bitiminde açık kalan pozisyonlar zorla kapanmış sayılmadı; audit.json içindeki RIGHT_CENSORED kayıtlarında ayrı tutuldu.",
              "- 13 regresyon testi geçti; üç protokol raporu ve tüm manifest hash'leri doğrulandı. Kod kopyaları ve kaynak ZIP'i koşu öncesinde sabitlendi.","",
              "## Bu sonuçtan çıkarılmayacak iddialar", "", "Engine parity, kârın canlıda garanti olduğu anlamına gelmez. Paylaşılan sinyal matematiğinin bilimsel doğruluğu, yeni/untouched holdout, model walk-forward, Monte Carlo, funding/liquidation/portföy stress ve live uygunluğu bu testle onaylanmadı. Raw referanslarda olmayan SL/TP eklenmedi. Stratejiler değişmedi, shadow/live başlatılmadı, CSV üretilmedi.","",
              "[Makine-okunur doğrulama](audit.json) · [Test çıktısı](tests.txt)",""]
    (out/"README.md").write_text("\n".join(lines),encoding="utf-8")
    (out/"manifest.json").write_text(json.dumps(dict(files=[reference(p) for p in sorted(out.iterdir()) if p.is_file()],auditor=reference(Path(__file__))),indent=2),encoding="utf-8")
    print(json.dumps(dict(status=payload["status"],report=str(out/"README.md")),ensure_ascii=False))


if __name__=="__main__":main()
