import json, glob, os

def walk(value, path=""):
    if isinstance(value, dict):
        if "net_return_bps" in value and "trade_count" in value:
            yield path, value
        for key, item in value.items():
            yield from walk(item, f"{path}/{key}")
    elif isinstance(value, list):
        for i, item in enumerate(value):
            yield from walk(item, f"{path}/{i}")

for filename in glob.glob("analysis/reports/*transition*.json"):
    try:
        data = json.loads(open(filename, encoding="utf-8").read())
    except Exception:
        continue
    if "long" not in json.dumps(data, ensure_ascii=False).lower():
        continue
    for path, item in walk(data):
        n = item.get("trade_count")
        net = item.get("net_return_bps")
        if isinstance(net, (int, float)) and float(net) >= 20000:
            print(os.path.basename(filename), path, n, round(float(net), 1), item.get("pf"))
