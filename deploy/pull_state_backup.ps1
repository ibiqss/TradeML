param([string]$Dest = 'C:\Users\ibiş\Desktop\TradeBOTU_backups')
# Copies the newest server snapshot (tradebot-state-backup) to this PC and checks its sha256 against the server manifest
# (2026-10-23 audit U8). Keeps every pulled archive; nothing is deleted here.
$ErrorActionPreference = 'Stop'
$key = 'C:\Users\ibiş\Desktop\SSH\tradebot-shadow-20260907'
$target = 'ubuntu@129.159.25.138'
$sshArgs = @('-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes', '-o', 'ConnectTimeout=15', '-i', $key, '-p', '48222')
New-Item -ItemType Directory -Force $Dest | Out-Null
$name = (& ssh.exe @sshArgs $target "sudo -n -u tradebot sh -c 'ls -1 /var/lib/tradebot-backup/tradebot_state_*.tar.gz | tail -1 | xargs basename'").Trim()
if (-not $name) { throw 'no snapshot on the server' }
$out = Join-Path $Dest $name
if (Test-Path $out) { Write-Output "already pulled: $out"; return }
& ssh.exe @sshArgs $target "sudo -n -u tradebot cat /var/lib/tradebot-backup/$name.json" > "$out.json"
& ssh.exe @sshArgs $target "sudo -n -u tradebot cat /var/lib/tradebot-backup/$name" > "$out.part"
$want = (Get-Content "$out.json" -Raw | ConvertFrom-Json).sha256
$got = (Get-FileHash "$out.part" -Algorithm SHA256).Hash.ToLower()
if ($got -ne $want) { throw "sha256 mismatch: $got != $want (kept as $out.part)" }
Move-Item "$out.part" $out
Write-Output "pulled $out ($((Get-Item $out).Length) bytes, sha256 ok)"
