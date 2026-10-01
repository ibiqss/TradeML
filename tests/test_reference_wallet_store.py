import pytest
from live_trading.core.reference_wallet_store import ReferenceWalletStore
from tests.test_reference_portfolio import request


HEALTH={s:"fresh" for s in ("BTC","ETH","SOL")}
MARKS={s:100. for s in HEALTH}


def test_bootstrap_duplicate_restart_and_gap(tmp_path):
    runtime=ReferenceWalletStore(tmp_path,deployment_hash="a"*64)
    with pytest.raises(RuntimeError,match="bootstrap"):
        runtime.apply(timestamp="2026-09-08T00:00Z",marks=MARKS,source_health=HEALTH)
    runtime.apply(timestamp="2026-09-08T00:00Z",marks=MARKS,source_health=HEALTH,bootstrap=True)
    args=dict(timestamp="2026-09-08T00:05Z",marks=MARKS,source_health=HEALTH,
              entries=[dict(event_id="entry",request=request())])
    result=runtime.apply(**args)
    assert result["events"][0]["status"]=="OPEN"
    runtime.close()
    resumed=ReferenceWalletStore(tmp_path,deployment_hash="a"*64)
    assert resumed.apply(**args)["status"]=="ALREADY_COMMITTED"
    with pytest.raises(RuntimeError,match="candle gap"):
        resumed.apply(timestamp="2026-09-08T00:15Z",marks=MARKS,source_health=HEALTH)
    assert resumed.state["checkpoint"]=="2026-09-08T00:05:00+00:00"
    resumed.close()


def test_owner_and_audit_failure(tmp_path,monkeypatch):
    runtime=ReferenceWalletStore(tmp_path,deployment_hash="a"*64)
    with pytest.raises(RuntimeError,match="already owned"):
        ReferenceWalletStore(tmp_path,deployment_hash="a"*64)
    runtime.apply(timestamp="2026-09-08T00:00Z",marks=MARKS,source_health=HEALTH,bootstrap=True)
    def fail(payload):
        raise OSError("disk full")
    monkeypatch.setattr(runtime.store,"save_paper_state",fail)
    with pytest.raises(OSError,match="disk full"):
        runtime.apply(timestamp="2026-09-08T00:05Z",marks=MARKS,source_health=HEALTH,
                      entries=[dict(event_id="e",request=request())])
    assert not runtime.wallet.state["positions"]
    assert runtime.state["checkpoint"]=="2026-09-08T00:00:00+00:00"
    runtime.close()


def test_funding_survives_restart_and_closed_net_reconciles_wallet(tmp_path):
    runtime=ReferenceWalletStore(tmp_path,deployment_hash="a"*64)
    runtime.apply(timestamp="2026-09-08T00:00Z",marks=MARKS,source_health=HEALTH,bootstrap=True)
    result=runtime.apply(timestamp="2026-09-08T00:05Z",marks=MARKS,source_health=HEALTH,
        entries=[dict(event_id="entry",request=request())])
    key=result["events"][0]["key"]
    runtime.apply(timestamp="2026-09-08T00:10Z",marks=MARKS,source_health=HEALTH,
        funding=[dict(event_id="funding",key=key,rate=.001,mark=100.)])
    runtime.close()
    resumed=ReferenceWalletStore(tmp_path,deployment_hash="a"*64)
    result=resumed.apply(timestamp="2026-09-08T00:15Z",marks=MARKS,source_health=HEALTH,
        exits=[dict(event_id="exit",key=key,price=100.,fee_rate=.0005)])
    closed=result["events"][0]
    assert closed["funding_pnl"]<0
    assert resumed.wallet.state["wallet"]-100.==pytest.approx(closed["net_pnl"])
    resumed.close()
