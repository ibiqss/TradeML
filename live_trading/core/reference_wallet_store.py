"""Single-owner atomic shared-wallet batches. No process/service activation."""
from copy import deepcopy
import hashlib
import json
from datetime import datetime, timezone, timedelta
from .runtime_store import RuntimeStore
from .reference_portfolio import ReferencePortfolio


def utc(value):
    stamp=datetime.fromisoformat(str(value).replace("Z","+00:00"))
    if stamp.tzinfo is None:
        raise ValueError("UTC-aware timestamp required")
    return stamp.astimezone(timezone.utc)


class ReferenceWalletStore:
    def __init__(self, directory, *, deployment_hash, global_cap=.20, equity=100.):
        if not isinstance(deployment_hash,str) or len(deployment_hash)!=64:
            raise ValueError("deployment hash required")
        self.store=RuntimeStore(directory,runtime_id="three_reference_portfolio")
        self.store.acquire_owner()
        try:
            saved=self.store.load_paper_state()
            if saved and saved["deployment_hash"]!=deployment_hash:
                raise ValueError("wallet deployment changed; reconciliation required")
            self.state=saved or dict(deployment_hash=deployment_hash,checkpoint=None,last_batch_hash=None,wallet=None)
            self.wallet=ReferencePortfolio(equity=equity,global_cap=global_cap,state=self.state["wallet"])
        except BaseException:
            self.store.release_owner()
            raise

    def apply(self, *, timestamp, marks, source_health, funding=(), exits=(), entries=(), bootstrap=False):
        stamp=utc(timestamp)
        if stamp.second or stamp.microsecond or stamp.minute%5:
            raise ValueError("exact 5m boundary required")
        if source_health != {"BTC":"fresh","ETH":"fresh","SOL":"fresh"}:
            raise RuntimeError("INCOMPLETE_RECOVERY: synchronized market sources missing")
        payload=dict(timestamp=stamp.isoformat(),marks=marks,funding=funding,exits=exits,entries=entries,bootstrap=bootstrap)
        digest=hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
        previous=self.state["checkpoint"]
        if previous:
            prior=utc(previous)
            if stamp==prior:
                if digest!=self.state["last_batch_hash"]:
                    raise RuntimeError("checkpoint payload changed")
                return {"status":"ALREADY_COMMITTED"}
            if stamp!=prior+timedelta(minutes=5):
                raise RuntimeError("INCOMPLETE_RECOVERY: wallet candle gap")
        elif not bootstrap or entries or exits or funding:
            raise RuntimeError("clean installation requires no-order bootstrap")
        before=deepcopy(self.wallet.state)
        envelope=deepcopy(self.state)
        try:
            with self.store.transaction():
                self.store.heartbeat_owner()
                result=self.wallet.batch(timestamp=stamp.isoformat(),marks=marks,funding=funding,exits=exits,entries=entries)
                envelope.update(wallet=self.wallet.state,checkpoint=stamp.isoformat(),last_batch_hash=digest,last_result=result)
                self.store.save_paper_state(envelope)
            self.state=deepcopy(envelope)
            return result
        except BaseException:
            self.wallet.state=before
            raise

    def close(self):
        self.store.release_owner()
