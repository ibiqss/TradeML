"""Sealed campaigns and transactional durable trial budgets, including failures."""
from __future__ import annotations

from datetime import datetime,timezone,timedelta
import json
from importlib.metadata import version
import os
from pathlib import Path
import sqlite3
import zipfile

from analysis.strategy_factory import research_governance as gov
from .contracts import validate, ID

ROOT=Path(__file__).resolve().parents[3]
HOME="analysis/research_protocol/mechanism_pipeline"


def now():return datetime.now(timezone.utc).isoformat()


def dependencies():
    import sys
    return dict(python=sys.version,packages={name:version(name) for name in ("numpy","pandas","pyarrow","backtrader","scikit-learn")})


def ref(root,path):return dict(path=Path(path).relative_to(root).as_posix(),sha256=gov.file_hash(Path(path)))


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("x",encoding="utf-8") as stream:json.dump(value,stream,indent=2,ensure_ascii=False,allow_nan=False,default=str)
    return path


def code_files(root):
    # Include transitive local helpers, not only the runner's direct imports.
    return sorted(p for base in ("analysis","data") for p in (root/base).rglob("*.py")
                  if not {"reports","__pycache__"}.intersection(p.relative_to(root).parts))


def seal(policy,root=ROOT):
    if policy.get("schema_version")!="mechanism_campaign_v1" or not ID.fullmatch(policy.get("campaign_id","")):
        raise ValueError("campaign identity required")
    if policy["symbols"] != ["BTC","ETH","SOL"] or policy["side"]!="LONG" or policy["timeframe"]!="1h":
        raise ValueError("approved research universe is BTC/ETH/SOL LONG 1h")
    start,end=map(lambda s:datetime.fromisoformat(s.replace("Z","+00:00")),(policy["start"],policy["end"]))
    if start.tzinfo is None or end.tzinfo is None or end-start!=timedelta(days=730):
        raise ValueError("explicit 730-day UTC scope required")
    if not policy["holdout_previously_seen"] or not 0<policy["max_proposals"]<=24:
        raise ValueError("inspected history must remain inspected; bounded campaign required")
    if policy["bootstrap_runs"]!=10000 or policy["random_runs"]<100:
        raise ValueError("production validation budget cannot be weakened")
    if not .99 <= policy["minimum_feature_coverage"] <= 1 or policy["minimum_evaluation_trades"] < 80 or policy["minimum_pf"] < 1.2:
        raise ValueError("coverage/trade/PF gates cannot be weakened")
    if policy["cost_scenarios"] != dict(S0=0,S1=20,S2=50,S3=100,S4=200):
        raise ValueError("locked raw cost sensitivity scenarios required")
    if not policy["allowed_horizons"] or any(type(h) is not int or h not in (24,48,72,96,120,144) for h in policy["allowed_horizons"]):
        raise ValueError("unsupported raw horizon")
    folder=root/HOME/"campaigns"/policy["campaign_id"]
    if folder.exists():raise ValueError("campaign immutable; existing campaign cannot be reset")
    inputs=[]
    for symbol in policy["symbols"]:
        for kind,path in (("ohlcv",f"data/historical/{symbol}USDT_1h.parquet"),
                          ("flow",f"data/microstructure/{symbol}USDT_aggtrades_1h.parquet"),
                          ("oi",f"data/futures_context/{symbol}USDT_metrics_5m.parquet"),
                          ("funding",f"data/futures_context/{symbol}USDT_funding.parquet")):
            item=ref(root,root/path); item.update(kind=kind,symbol=symbol);inputs.append(item)
    baseline=ref(root,gov.resolve(root,policy["baseline_ledger"]))
    catalog=ref(root,root/"analysis/reports/strategy_surface_20260903.json")
    sources=[ref(root,p) for p in code_files(root)]
    folder.mkdir(parents=True)
    archive=folder/"code.zip"
    with zipfile.ZipFile(archive,"x",compression=zipfile.ZIP_DEFLATED) as bundle:
        for item in sources:bundle.write(root/item["path"],item["path"])
    payload=dict(policy=policy,inputs=inputs,baseline=baseline,catalog=catalog,code=sources,
                 archive=ref(root,archive),dependencies=dependencies(),sealed_at=now(),security_boundary="application integrity, not an OS sandbox")
    payload["seal_hash"]=gov.digest(payload)
    write(folder/"campaign.json",payload)
    with db(root) as con:
        con.execute("INSERT INTO campaigns VALUES (?,?)",(policy["campaign_id"],payload["seal_hash"]))
    return folder/"campaign.json"


def load_campaign(campaign_id,root=ROOT,verify=True):
    if not ID.fullmatch(campaign_id):raise ValueError("invalid campaign id")
    path=root/HOME/"campaigns"/campaign_id/"campaign.json"
    payload=gov.read(path)
    if payload["seal_hash"]!=gov.digest({k:v for k,v in payload.items() if k!="seal_hash"}):raise ValueError("campaign seal drift")
    if verify:
        if payload["dependencies"]!=dependencies():raise ValueError("dependency version drift")
        for item in payload["inputs"]+payload["code"]+[payload["baseline"],payload["catalog"],payload["archive"]]:gov.reference(root,item)
    return payload


def db(root=ROOT):
    path=root/HOME/"trial_store.sqlite";path.parent.mkdir(parents=True,exist_ok=True)
    con=sqlite3.connect(path,timeout=30)
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA foreign_keys=ON")
    con.execute("CREATE TABLE IF NOT EXISTS campaigns(id TEXT PRIMARY KEY, seal TEXT NOT NULL)")
    con.execute("CREATE TABLE IF NOT EXISTS trials(campaign TEXT NOT NULL, id TEXT NOT NULL, signature TEXT NOT NULL, proposal_hash TEXT NOT NULL, status TEXT NOT NULL, started TEXT NOT NULL, finished TEXT, pid INTEGER, result TEXT, PRIMARY KEY(campaign,id), UNIQUE(campaign,signature), FOREIGN KEY(campaign) REFERENCES campaigns(id))")
    con.execute("CREATE TABLE IF NOT EXISTS events(sequence INTEGER PRIMARY KEY AUTOINCREMENT,campaign TEXT,id TEXT,time TEXT,event TEXT,payload TEXT)")
    con.commit()
    return con


def claim(campaign,proposal,root=ROOT):
    validate(proposal,campaign["policy"])
    identity=proposal["proposal_id"]; cid=campaign["policy"]["campaign_id"]
    signature=gov.digest({k:proposal[k] for k in ("regime","setup","trigger","confirmation","invalidation","horizon_bars")})
    with db(root) as con:
        con.execute("BEGIN IMMEDIATE")
        saved=con.execute("SELECT seal FROM campaigns WHERE id=?",(cid,)).fetchone()
        if not saved or saved[0]!=campaign["seal_hash"]:raise ValueError("unregistered or replaced campaign")
        if con.execute("SELECT 1 FROM trials WHERE campaign=? AND (id=? OR signature=?)",(cid,identity,signature)).fetchone():
            raise ValueError("duplicate trial/mechanism; cached result only, no budget reset")
        count=con.execute("SELECT count(*) FROM trials WHERE campaign=?",(cid,)).fetchone()[0]
        if count>=campaign["policy"]["max_proposals"]:raise ValueError("CAMPAIGN_BUDGET_EXHAUSTED; no automatic new campaign")
        con.execute("INSERT INTO trials VALUES (?,?,?,?,?,?,?,?,?)",(cid,identity,signature,gov.digest(proposal),"RUNNING",now(),None,os.getpid(),None))
        con.execute("INSERT INTO events(campaign,id,time,event,payload) VALUES (?,?,?,?,?)",(cid,identity,now(),"CLAIMED",json.dumps(dict(ordinal=count+1))))
    return root/HOME/"runs"/cid/identity


def event(cid,identity,kind,payload,root=ROOT):
    with db(root) as con:
        con.execute("INSERT INTO events(campaign,id,time,event,payload) VALUES (?,?,?,?,?)",(cid,identity,now(),kind,json.dumps(payload,allow_nan=False)))


def finish(cid,identity,status,result,root=ROOT):
    if status not in {"COMPLETE","ERROR","INTERRUPTED"}:raise ValueError("invalid terminal state")
    with db(root) as con:
        if con.execute("UPDATE trials SET status=?,finished=?,result=? WHERE campaign=? AND id=? AND status='RUNNING'",(status,now(),json.dumps(result),cid,identity)).rowcount!=1:
            raise ValueError("trial is not running")
    event(cid,identity,status,result,root)


def status(cid,root=ROOT):
    with db(root) as con:
        columns=["id","status","started","finished","pid","result"]
        rows=con.execute("SELECT id,status,started,finished,pid,result FROM trials WHERE campaign=? ORDER BY started",(cid,)).fetchall()
    return [dict(zip(columns,row)) for row in rows]
