import glob, json, math, os

def walk(value, out):
    if isinstance(value, dict):
        net = value.get("net_return_bps")
        if isinstance(net, (int, float)) and math.isfinite(net):
            out.append(value)
        for child in value.values():
            walk(child, out)
    elif isinstance(value, list):
        for child in value:
            walk(child, out)

rows = []
keywords = ("long", "upside", "trend", "continuation", "regime", "alpha", "mechanism")
for path in glob.glob("analysis/reports/*.json"):
    if not any(key in os.path.basename(path).lower() for key in keywords):
        continue
    try:
        with open(path, encoding="utf-8") as handle:
            doc = json.load(handle)
    except Exception:
        continue
    values = []
    walk(doc, values)
    if values:
        best = max(values, key=lambda item: item["net_return_bps"])
        rows.append((best["net_return_bps"], os.path.basename(path), best))
for net, name, value in sorted(rows, reverse=True)[:120]:
    print(net, name, value.get("trade_count"), value.get("pf"), value.get("max_dd_bps"), value.get("status"))
