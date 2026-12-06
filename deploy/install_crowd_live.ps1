# Install a fresh dry executor, or update a settled live installation under the executor lock.
[CmdletBinding()]
param([switch]$UpdateOnly)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$target = 'ubuntu@129.159.25.138'
$key = 'C:\Users\ibiş\Desktop\SSH\tradebot-shadow-20260907'
$options = @('-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','ConnectTimeout=15','-i',$key)
$ssh = $options + @('-p','48222',$target)
$mapping = [ordered]@{
    'config/crowd_live_authorization.json' = '/opt/tradebot/crowd-live/live_allowed.json'
    'tools/live_vs_paper.py' = '/opt/tradebot/crowd-live/live_vs_paper.py'
    'deploy/systemd/tradebot-crowd-live.service' = '/etc/systemd/system/tradebot-crowd-live.service'
    'tools/crowd_live.py' = '/opt/tradebot/crowd-live/crowd_live.py'
}
if ($UpdateOnly) {
    $mapping['deploy/systemd/tradebot-crowd-exchange-journal.service'] = '/etc/systemd/system/tradebot-crowd-exchange-journal.service'
} else {
    $mapping['deploy/systemd/tradebot-crowd-live.timer'] = '/etc/systemd/system/tradebot-crowd-live.timer'
    $mapping['deploy/systemd/tradebot-unit-alert@.service'] = '/etc/systemd/system/tradebot-unit-alert@.service'
}
$stage = & ssh.exe @ssh 'mktemp -d /tmp/crowd-update.XXXXXXXX'
if ($LASTEXITCODE -ne 0 -or $stage -notmatch '^/tmp/crowd-update\.[a-zA-Z0-9]{8}$') { throw 'Upload directory unavailable.' }
$files = @($mapping.Keys | ForEach-Object { Join-Path $repo $_ })
& scp.exe @options -P 48222 @files "${target}:$stage/"
if ($LASTEXITCODE -ne 0) { throw 'Upload failed.' }
$remote = @('set -eu', "cd '$stage'")
if ($UpdateOnly) {
    $remote += @'
systemctl is-active --quiet tradebot-crowd-live.timer
test "$(systemctl show -p ActiveState --value tradebot-crowd-live.service)" = inactive
runuser -u tradebot -- python3 -I -B - <<'PY'
import json, sys, time
from pathlib import Path
sys.path.insert(0, "/opt/tradebot/crowd-live")
from crowd_live import Binance
state = Path("/var/lib/tradebot/crowd_live")
old = json.loads((state / "state.json").read_text())
assert old["day"] == int(time.time() // 86400) * 86400000 and 2 <= time.gmtime().tm_hour < 23
assert not old["killed"] and not (state / "KILL").exists()
coin = old["coins"]["SOL"]
assert coin["phase"] == "SETTLED" and not coin["cid"]
env = dict(line.split("=",1) for line in Path("/etc/tradebot/crowd_live.env").read_text().splitlines() if "=" in line and not line.startswith("#"))
assert env["CROWD_LIVE_MODE"] == "live" and env["CROWD_LIVE_SYMBOLS"] == "SOL"
api = Binance("https://fapi.binance.com", env["BINANCE_API_KEY"], env["BINANCE_API_SECRET"])
api.sync_time()
qty = api.position("SOL")
assert qty == (0 if coin["stopped"] else coin["held"])
open_reg = api._call("GET","/fapi/v1/openOrders",{"symbol":"SOLUSDT"},signed=True)
allowed_tp = coin.get("tp_cid") if qty else None
assert all(o.get("clientOrderId") == allowed_tp for o in open_reg)
if qty:
    assert any(x["clientAlgoId"] == coin["stop_cid"] and x["algoStatus"] == "NEW"
               and x["side"] == ("BUY" if qty < 0 else "SELL") and x["orderType"] == "STOP_MARKET"
               and x["workingType"] == "MARK_PRICE" and str(x["closePosition"]).lower() == "true"
               and float(x["triggerPrice"]) == coin["stop_trigger"] for x in api.stops("SOL"))
print("Settled SOL position and exchange orders verified:", qty)
PY
'@
    $records = Get-Content (Join-Path $repo 'deploy/deployments.jsonl') | ForEach-Object { $_ | ConvertFrom-Json }
} else {
    $remote += @'
test ! -e /opt/tradebot/crowd-live/crowd_live.py
test ! -e /etc/tradebot/crowd_live.env
install -d -o root -g root -m 755 /opt/tradebot/crowd-live
install -d -o tradebot -g tradebot -m 750 /var/lib/tradebot/crowd_live
install -o root -g tradebot -m 640 /dev/null /etc/tradebot/crowd_live.env
echo CROWD_LIVE_MODE=dry > /etc/tradebot/crowd_live.env
'@
}
foreach ($pair in $mapping.GetEnumerator()) {
    $name = Split-Path $pair.Key -Leaf
    $dest = $pair.Value
    $sha = (Get-FileHash (Join-Path $repo $pair.Key)).Hash.ToLowerInvariant()
    $remote += "echo '$sha  $name' | sha256sum -c -"
    if ($UpdateOnly) {
        $prev = @($records | Where-Object { $_.all_match -and $_.files.PSObject.Properties[$dest] })[-1]
        if ($prev) {
            $oldHash = $prev.files.PSObject.Properties[$dest].Value.server
            if ($oldHash -notmatch '^[a-f0-9]{64}$') { throw "Missing hash for $dest" }
            $remote += "echo '$oldHash  $dest' | sha256sum -c - || echo '$sha  $dest' | sha256sum -c -"
        } elseif ($name -ne 'crowd_live_authorization.json') { throw "Missing receipt for $dest" }
    }
    $remote += "install -o root -g root -m 644 '$name' '$dest.next'"
    $remote += "echo '$sha  $dest.next' | sha256sum -c -"
}
if ($UpdateOnly) {
    $remote += @'
# Verify the new executable accepts the current operator settings without dispatching any orders.
runuser -u tradebot -- python3 -I -B - <<'PY'
import os, runpy
from pathlib import Path
import tempfile
root = Path("/opt/tradebot/crowd-live")
settings = Path("/etc/tradebot/crowd_live.env").read_text().splitlines()
os.environ.update(line.split("=",1) for line in settings if line.startswith("CROWD_LIVE_") and "=" in line)
module = runpy.run_path(str(root / "crowd_live.py.next"))
with tempfile.TemporaryDirectory() as tmp:
    cfgdir = Path(tmp)
    (cfgdir / "live_allowed.json").write_bytes((root / "live_allowed.json.next").read_bytes())
    assert module["config"](cfgdir)["mode"] == "live"
PY
'@
}
foreach ($dest in $mapping.Values) { $remote += "mv -fT '$dest.next' '$dest'" }
$remote += 'systemctl daemon-reload'
if (-not $UpdateOnly) { $remote += 'systemctl enable --now tradebot-crowd-live.timer' }
$remote += 'systemctl is-active tradebot-crowd-live.timer'
foreach ($f in $files) { $remote += "unlink '$(Split-Path $f -Leaf)'" }
$remote += @('cd /', "rmdir '$stage'")
$runner = if ($UpdateOnly) { 'sudo -n flock -n /var/lib/tradebot/crowd_live/.lock bash -s' } else { 'sudo -n bash -s' }
(($remote -join "`n").Replace("`r","") + "`n# end") | & ssh.exe @ssh $runner
if ($LASTEXITCODE -ne 0) { throw 'Remote safety check or installation failed.' }
$pairs = @($mapping.GetEnumerator() | ForEach-Object { "$($_.Key)=$($_.Value)" })
& (Join-Path $repo '.venv/Scripts/python.exe') (Join-Path $repo 'tools/record_deployment.py') crowd-live @pairs
if ($LASTEXITCODE -ne 0) { throw 'Deployment hash verification failed.' }
