# Operator-only: switches the CROWD executor on the server from dry to LIVE (real Binance USD-M orders).
# The API key / secret are typed here by the operator (or read from the git-ignored repo .env with -FromDotEnv), go to the server over ssh stdin (never on a command line, never in the repo),
# and are written only to /etc/tradebot/crowd_live.env (root:tradebot 640).
#
# What it does, in order:
#   1. stops tradebot-crowd-live.timer (no run while switching)
#   2. moves the old dry-account files out of /var/lib/tradebot/crowd_live into dry_archive_<UTC time>/ (kept, not deleted); the
#      dry fleet in fleet/ is untouched
#   3. writes the env file: MODE=live, LEG=F (CROWD-F1), SCALE=1.0, KILL_DD=0.35, EQUITY_CAP=<EquityCap>, CONFIRM, keys
#   4. API key permission check (futures on, withdrawals off, IP restricted; fails otherwise) and read-only preflight against the real account (time, one-way mode, equity, positions, open stops); no orders
#   5. only after you type EVET: seeds state.json so today is skipped (first trade at the next 00:00 UTC decision) unless -EnterToday,
#      then starts the timer again
# If the preflight fails or you do not type EVET, the env goes back to CROWD_LIVE_MODE=dry and the timer is restarted in dry mode.
#
# Requirements: deploy/install_crowd_live.ps1 already ran with config/crowd_live_authorization.json (live_allowed.json = true);
# a Binance account / sub-account holding only the live capital, USD-M futures, one-way mode, no manual trades on BTC/ETH/SOL;
# an API key with futures trading only, NO withdrawal, IP restricted to the server address.
param(
    [double]$EquityCap = 20,
    [switch]$EnterToday,
    [switch]$FromDotEnv
)
$ErrorActionPreference = 'Stop'
$key = 'C:\Users\ibiş\Desktop\SSH\tradebot-shadow-20260907'
$target = 'ubuntu@129.159.25.138'
$sshArgs = @('-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes', '-o', 'ConnectTimeout=15', '-i', $key, '-p', '48222', $target)

function Plain([Security.SecureString]$s) { [Runtime.InteropServices.Marshal]::PtrToStringBSTR([Runtime.InteropServices.Marshal]::SecureStringToBSTR($s)) }
if ($FromDotEnv) {  # repo .env (git-ignored): BINANCE_API_KEY / BINANCE_API_SECRET; values are never printed
    $dot = @{}
    Get-Content (Join-Path (Resolve-Path (Join-Path $PSScriptRoot '..')).Path '.env') | ForEach-Object {
        if ($_ -match '^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*"?([^"\r]*)"?\s*$') { $dot[$Matches[1]] = $Matches[2] }
    }
    $apiKey, $apiSecret = $dot['BINANCE_API_KEY'], $dot['BINANCE_API_SECRET']
    if ($dot['TESTNET'] -match '^(?i)(true|1)$' -or $dot['DEMO_TRADING'] -match '^(?i)(true|1)$') { throw '.env says TESTNET / DEMO_TRADING: these are not live keys' }
} else {
    $apiKey = Plain (Read-Host 'Binance API key' -AsSecureString)
    $apiSecret = Plain (Read-Host 'Binance API secret' -AsSecureString)
}
if ($apiKey -notmatch '^[A-Za-z0-9]{20,128}$' -or $apiSecret -notmatch '^[A-Za-z0-9]{20,128}$') { throw 'key / secret must be letters and digits only' }

$envLive = "CROWD_LIVE_MODE=live`nCROWD_LIVE_CONFIRM=I_ACCEPT_REAL_ORDERS`nCROWD_LIVE_LEG=G`nCROWD_LIVE_SCALE=1.5`nCROWD_LIVE_SYMBOLS=SOL`nCROWD_LIVE_LEVERAGE=1`nCROWD_LIVE_KILL_DD=0.35`nCROWD_LIVE_EQUITY_CAP=$EquityCap`nCROWD_LIVE_DRY_EQUITY=100`nBINANCE_API_KEY=$apiKey`nBINANCE_API_SECRET=$apiSecret`n"
$b64 = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($envLive))

$step1 = @"
set -e
sudo -n test "`$(sudo -n python3 -c 'import json;print(json.load(open("/opt/tradebot/crowd-live/live_allowed.json"))["allow_live_orders"])')" = True || { echo 'live_allowed.json is not true: run deploy/install_crowd_live.ps1 first'; exit 3; }
sudo -n systemctl stop tradebot-crowd-live.timer
sudo -n systemctl stop tradebot-crowd-live.service || true
L=/var/lib/tradebot/crowd_live
A=`$L/dry_archive_`$(date -u +%Y%m%dT%H%M%SZ)
sudo -n -u tradebot mkdir -p `$A
for f in state.json equity.jsonl events.jsonl dry_account.json status.json live_vs_paper.json; do
  if sudo -n test -e `$L/`$f; then sudo -n -u tradebot mv `$L/`$f `$A/; fi
done
echo "dry files moved to `$A"
echo '$b64' | base64 -d | sudo -n tee /etc/tradebot/crowd_live.env >/dev/null
sudo -n chown root:tradebot /etc/tradebot/crowd_live.env
sudo -n chmod 640 /etc/tradebot/crowd_live.env
cat > /tmp/apir.py <<'PY'
import hashlib, hmac, json, os, time, urllib.request
k, s = os.environ["BINANCE_API_KEY"], os.environ["BINANCE_API_SECRET"]
q = f"timestamp={int(time.time() * 1000)}&recvWindow=5000"
q += "&signature=" + hmac.new(s.encode(), q.encode(), hashlib.sha256).hexdigest()
r = json.loads(urllib.request.urlopen(urllib.request.Request("https://api.binance.com/sapi/v1/account/apiRestrictions?" + q, headers={"X-MBX-APIKEY": k}), timeout=20).read())
want = dict(enableFutures=True, enableWithdrawals=False, ipRestrict=True)
print("api key permissions:", {x: r.get(x) for x in ("enableReading", "enableFutures", "enableSpotAndMarginTrading", "enableWithdrawals", "enableInternalTransfer", "ipRestrict")})
bad = [f"{x} should be {v}" for x, v in want.items() if r.get(x) is not v]
if bad:
    raise SystemExit("API KEY NOT SAFE / NOT USABLE: " + "; ".join(bad))
PY
chmod 644 /tmp/apir.py
sudo -n -u tradebot bash -c 'set -a; . /etc/tradebot/crowd_live.env; set +a; python3 /tmp/apir.py' || { rm -f /tmp/apir.py; exit 4; }
rm -f /tmp/apir.py
sudo -n -u tradebot bash -c 'set -a; . /etc/tradebot/crowd_live.env; set +a; python3 /opt/tradebot/crowd-live/crowd_live.py --state /var/lib/tradebot/crowd_live --paper-state /var/lib/tradebot/crowd_paper --preflight'
"@
$apiKey = $null; $apiSecret = $null; $envLive = $null

$revert = @"
set -e
sudo -n sed -i -e 's/^CROWD_LIVE_MODE=.*/CROWD_LIVE_MODE=dry/' -e '/^CROWD_LIVE_CONFIRM=/d' /etc/tradebot/crowd_live.env
sudo -n systemctl start tradebot-crowd-live.timer
echo 'reverted to dry mode, timer started'
"@

Write-Host "`n--- switching to live + read-only preflight ---"
($step1.Replace("`r", "") + "`n# end: PowerShell appends CRLF, which must land on this comment line") | & ssh.exe @sshArgs 'bash -s'
$ok = $LASTEXITCODE -eq 0
$step1 = $null; $b64 = $null
if (-not $ok) {
    Write-Host 'Preflight FAILED (wrong key, IP not whitelisted, hedge mode, or no futures permission). Reverting to dry.'
    ($revert.Replace("`r", "") + "`n# end: PowerShell appends CRLF, which must land on this comment line") | & ssh.exe @sshArgs 'bash -s'
    exit 1
}
Write-Host "`nCheck above: one_way true, equity about $EquityCap USD, positions 0, open_stops 0."
$answer = Read-Host 'Gercek emirleri acmak icin EVET yaz'
if ($answer -cne 'EVET') {
    ($revert.Replace("`r", "") + "`n# end: PowerShell appends CRLF, which must land on this comment line") | & ssh.exe @sshArgs 'bash -s'
    exit 1
}
$seed = if ($EnterToday) { '' } else {
    'sudo -n -u tradebot python3 -c "import json,time; d=int(time.time()*1000)//86400000*86400000; open(''/var/lib/tradebot/crowd_live/state.json'',''w'').write(json.dumps(dict(day=d, peak=None, killed=False, coins={}, notes=[''live start 2026-11-15: today skipped''])))"; echo "today skipped: first live plan at the next 00:00 UTC decision"'
}
$step2 = @"
set -e
$seed
sudo -n systemctl start tradebot-crowd-live.timer
sudo -n systemctl start tradebot-crowd-live.service || true
systemctl show tradebot-crowd-live.service -p Result
sudo -n grep -v -i -E 'KEY|SECRET' /etc/tradebot/crowd_live.env
sudo -n -u tradebot tail -c 900 /var/lib/tradebot/crowd_live/status.json
"@
($step2.Replace("`r", "") + "`n# end: PowerShell appends CRLF, which must land on this comment line") | & ssh.exe @sshArgs 'bash -s'
if ($LASTEXITCODE -ne 0) { throw 'start failed: check journalctl -u tradebot-crowd-live' }
Write-Host "`nLIVE. Kill: create /var/lib/tradebot/crowd_live/KILL on the server (flattens and stays flat)."
