import asyncio
import pytest
from live_trading.core.reference_collector import ReferenceCollector, PublicREST
from live_trading.core.reference_flow_stream import iso


def test_only_public_endpoints():
    with pytest.raises(ValueError,match="PUBLIC_ENDPOINT_NOT_ALLOWED"):
        asyncio.run(PublicREST().get("/fapi/v1/order",symbol="BTCUSDT"))


def test_malformed_public_message_is_rejected_at_message_boundary(tmp_path):
    collector=ReferenceCollector(tmp_path)
    with pytest.raises(ValueError,match="PUBLIC_MESSAGE_MAPPING_REQUIRED"):
        asyncio.run(collector.message(None))


def test_malformed_oi_row_is_rejected_without_attribute_error(tmp_path):
    collector=ReferenceCollector(tmp_path)

    class FakeRest:
        async def get(self,path,**params):
            return [None]

    collector.rest=FakeRest()
    with pytest.raises(ValueError,match="OI_RESPONSE_IDENTITY"):
        asyncio.run(collector.poll_oi("BTCUSDT"))


def test_flow_checkpoint_repair_and_restart(tmp_path):
    collector=ReferenceCollector(tmp_path)
    event=lambda i,t:dict(e="aggTrade",s="BTCUSDT",a=i,T=t,p="100",q="1",m=False)
    class FakeRest:
        async def get(self,path,**params):
            assert params["fromId"]==2
            return [event(2,3600000)]
    collector.rest=FakeRest()
    asyncio.run(collector.message(event(1,10)))
    asyncio.run(collector.message(event(3,7200000)))
    collector.flush()
    rows=collector.store.read("flow_1h","BTCUSDT",since=iso(0))
    assert [r["payload"]["coverage_verified"] for r in rows]==[False,True]
    restarted=ReferenceCollector(tmp_path)
    assert restarted.flows["BTCUSDT"].state["last_id"]==3
    asyncio.run(restarted.message(event(3,7200000)))
    restarted.flush()
    assert len(restarted.store.read("flow_1h","BTCUSDT",since=iso(0)))==2


def test_socket_health_persists_decoded_message_heartbeat(tmp_path):
    collector=ReferenceCollector(tmp_path)
    received='2026-09-08T00:00:01+00:00'
    collector.socket_state['market']='CONNECTED'
    collector.socket_heartbeat['market']=received
    collector.socket_event_time['market']='2026-09-08T00:00:00+00:00'
    collector.flush()
    health=collector.store.status('socket:market')
    assert health['updated_at']==received
    assert health['payload']['last_message_at']==received
    assert health['payload']['last_event_time']=='2026-09-08T00:00:00+00:00'


def test_socket_transition_without_message_is_not_a_heartbeat(tmp_path):
    collector=ReferenceCollector(tmp_path)
    collector.store.health('socket:market','2026-09-08T00:00:00+00:00',dict(
        status='CONNECTED',last_message_at=None,last_event_time=None))
    assert collector.store.status('socket:market')['payload']['last_message_at'] is None


def test_mark_event_time_is_not_future_funding_time(tmp_path):
    collector=ReferenceCollector(tmp_path)
    asyncio.run(collector.message(dict(e="markPriceUpdate",s="BTCUSDT",E=1000,T=999999,
                                      p="100",r="0.001")))
    collector.flush()
    assert collector.store.status("mark:BTCUSDT")["payload"]["event_time"]==iso(1000)


def test_flow_commit_rolls_back_cursor_on_conflicting_bar(tmp_path):
    collector=ReferenceCollector(tmp_path)
    store=collector.store
    bar=dict(bar_open=iso(0),coverage_verified=False)
    store.commit_flow("BTCUSDT",iso(10),dict(last_id=1),[bar])
    with pytest.raises(RuntimeError):
        store.commit_flow("BTCUSDT",iso(20),dict(last_id=2),[{**bar,"coverage_verified":True}])
    assert store.status("flow_state:BTCUSDT")["payload"]["last_id"]==1
