"""Read-only public Binance market probe on the pinned existing host."""
import json
from pathlib import Path
import subprocess
import argparse

ROOT=Path(__file__).resolve().parents[1]
SCRIPT='''import json,urllib.request
base="https://fapi.binance.com"
paths=["/fapi/v1/time","/fapi/v1/klines?symbol=BTCUSDT&interval=1h&limit=2",
"/futures/data/openInterestHist?symbol=BTCUSDT&period=5m&limit=2",
"/fapi/v1/fundingRate?symbol=BTCUSDT&limit=2","/fapi/v1/depth?symbol=BTCUSDT&limit=5"]
for path in paths:
    try:
        with urllib.request.urlopen(base+path,timeout=15) as response:
            data=json.load(response)
        print(json.dumps({"endpoint":path.split("?")[0],"status":"OK","sample":data}))
    except Exception as exc:
        print(json.dumps({"endpoint":path.split("?")[0],"status":"ERROR","error_type":type(exc).__name__}))
'''

WS_SCRIPT='''import asyncio,json,websockets
async def probe(path):
    try:
        async with websockets.connect("wss://fstream.binance.com"+path,open_timeout=10) as ws:
            payload=json.loads(await asyncio.wait_for(ws.recv(),timeout=15))
            data=payload.get("data",payload)
            print(json.dumps({"path":path,"status":"OK","event":data.get("e"),
                "aggregate_id_present":"a" in data,"event_time":data.get("T"),"keys":list(data)}),flush=True)
    except Exception as exc:
        print(json.dumps({"path":path,"status":"ERROR","error_type":type(exc).__name__}),flush=True)
async def main():
    await asyncio.gather(*(probe(p) for p in ["/market/ws/btcusdt@aggTrade","/market/ws/btcusdt@kline_1h",
        "/public/ws/btcusdt@bookTicker","/market/ws/btcusdt@markPrice@1s"]))
asyncio.run(main())
'''


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--websocket",action="store_true")
    args=parser.parse_args()
    target=json.loads((ROOT/"deploy/oracle_shadow_target.json").read_text(encoding="utf-8"))
    if (target["public_ip"],target["ssh_port"])!=("129.159.25.138",48222):
        raise ValueError("unexpected server identity")
    command=["ssh","-o","BatchMode=yes","-o","StrictHostKeyChecking=yes","-o","ConnectTimeout=15",
             "-i",target["private_key_path"],"-p",str(target["ssh_port"]),
             target["ssh_username"]+"@"+target["public_ip"],
             "sudo -n -u tradebot /opt/tradebot/venvs/three-reference-staging-20260908v1/bin/python -" if args.websocket else "python3 -"]
    result=subprocess.run(command,input=WS_SCRIPT if args.websocket else SCRIPT,text=True,capture_output=True,timeout=100)
    print(result.stdout)
    if result.returncode:
        raise SystemExit("public probe transport failed")


if __name__=="__main__": main()
