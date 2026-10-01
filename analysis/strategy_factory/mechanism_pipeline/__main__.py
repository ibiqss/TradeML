"""Mechanism-only CLI. Maintenance sealing is not a research-agent operation."""
import argparse
import json
from pathlib import Path
from . import store
from .contracts import FEATURES, validate


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    sub.add_parser("catalog")
    p=sub.add_parser("maintainer-seal");p.add_argument("policy",type=Path)
    for name in ("check","run"):
        p=sub.add_parser(name);p.add_argument("proposal",type=Path);p.add_argument("--campaign",required=True)
    for name in ("status","preflight"):
        p=sub.add_parser(name);p.add_argument("--campaign",required=True)
    p=sub.add_parser("verify");p.add_argument("report",type=Path)
    a=parser.parse_args()
    if a.command=="catalog": result=dict(features=sorted(FEATURES),language="docs/MECHANISM_AGENT_HANDOFF.md")
    elif a.command=="maintainer-seal": result=dict(campaign=str(store.seal(store.gov.read(a.policy))))
    elif a.command=="status": result=store.status(a.campaign)
    elif a.command=="check":
        c=store.load_campaign(a.campaign);validate(store.gov.read(a.proposal),c["policy"])
        result=dict(status="PROPOSAL_CONTRACT_PASS",scientific_acceptance=False)
    elif a.command=="run":
        from .runner import run
        result=dict(report=str(run(a.campaign,a.proposal)))
    elif a.command=="verify":
        from .runner import verify_authority
        r=store.gov.read(a.report)
        result=dict(contract=store.gov.validate_report(r,store.ROOT),authority=verify_authority(r))
    else:
        from .data import load
        from .signals import build_features
        c=store.load_campaign(a.campaign);raw,_,coverage=load(c,store.ROOT)
        f=build_features(raw)
        result=dict(status="DATA_PREFLIGHT_ONLY",coverage=coverage,feature_coverage={s:v.loc[c['policy']['start']:c['policy']['end'],sorted(FEATURES)].notna().mean().to_dict() for s,v in f.items()},strategy_run=False)
    print(json.dumps(result,indent=2,default=str,allow_nan=False))


if __name__=="__main__":main()
