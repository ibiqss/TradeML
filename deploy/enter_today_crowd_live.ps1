# Operator-only: removes the "today skipped" seed of deploy/enable_crowd_live.ps1 so the live CROWD executor plans TODAY's decision now.
# After 01:00 UTC the executor does not wait for a limit fill: it sends a MARKET order for today's target at the current price
# (not the 00:00 decision close), then places the disaster stop. Real order. Nothing happens unless you type EVET.
# Refuses unless: mode live, not killed, state.day is today and no coin was planned today.
$ErrorActionPreference = 'Stop'
$key = 'C:\Users\ibiş\Desktop\SSH\tradebot-shadow-20260907'
$target = 'ubuntu@129.159.25.138'
$sshArgs = @('-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes', '-o', 'ConnectTimeout=15', '-i', $key, '-p', '48222', $target)
$end = "`n# end: PowerShell appends CRLF, which must land on this comment line"

$show = @'
set -e
sudo -n -u tradebot python3 - <<'PY'
import json, time
L, P = "/var/lib/tradebot/crowd_live/", "/var/lib/tradebot/crowd_paper/"
day = int(time.time() * 1000) // 86400000 * 86400000
iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(day / 1000))
st, status = json.load(open(L + "state.json")), json.load(open(L + "status.json"))
if status["mode"] != "live" or st.get("killed") or st.get("day") != day or st.get("coins"):
    raise SystemExit(f"refused: mode {status['mode']}, killed {st.get('killed')}, state day is today {st.get('day') == day}, planned coins {list(st.get('coins') or {})}")
print(f"equity {status['equity']:.2f} USD | decisions for {iso[:10]}:")
for line in open(P + "decisions.jsonl"):
    d = json.loads(line)
    if d["time"] == iso:
        print(f"  {d['symbol']}: CROWD_MA200 {d['CROWD_MA200']:+g} | z24 {float(d.get('z24') or 0):+.2f} | decision close {d['close_at_decision_time']}")
PY
'@
($show.Replace("`r", "") + $end) | & ssh.exe @sshArgs 'bash -s'
if ($LASTEXITCODE -ne 0) { throw 'not in the skipped-today state: nothing changed' }

Write-Host "`nThe executor will send MARKET orders for today's targets at the current price (leg F: only coins with |z24| >= 0.75 and above the exchange minimum)."
$answer = Read-Host 'Bugunku karara simdi girmek icin EVET yaz'
if ($answer -cne 'EVET') { Write-Host 'Iptal: hicbir sey degismedi.'; exit 1 }

$go = @'
set -e
sudo -n systemctl stop tradebot-crowd-live.service || true
sudo -n -u tradebot python3 - <<'PY'
import json, os, time
p = "/var/lib/tradebot/crowd_live/state.json"
st = json.load(open(p))
day = int(time.time() * 1000) // 86400000 * 86400000
assert st.get("day") == day and not st.get("coins") and not st.get("killed")
st["day"] = day - 86400000
st["notes"] = (st.get("notes") or []) + [f"operator entered today's decision late at {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}"]
open(p + ".tmp", "w").write(json.dumps(st, indent=1))
os.replace(p + ".tmp", p)
PY
sudo -n systemctl start tradebot-crowd-live.service || true
systemctl show tradebot-crowd-live.service -p Result
sudo -n -u tradebot tail -n 6 /var/lib/tradebot/crowd_live/events.jsonl
'@
($go.Replace("`r", "") + $end) | & ssh.exe @sshArgs 'bash -s'
if ($LASTEXITCODE -ne 0) { throw 'failed: check journalctl -u tradebot-crowd-live' }
Write-Host "`nDone. Telegram shows the plan and the GIRIS line with the stop."
