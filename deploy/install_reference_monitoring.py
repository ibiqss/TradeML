"""Install allowlisted monitoring secrets outside the release, without messages.

Uses the existing pinned SSH target/key. Never prints credentials and never
replaces an existing env file. No trading credentials are transferred.
"""
import json
from pathlib import Path
import re
import shlex
import subprocess
from dotenv import dotenv_values

ROOT=Path(__file__).resolve().parents[1]

REMOTE = r'''
import json,os,sys,urllib.request
v=json.load(sys.stdin)
if set(v)!={"TELEGRAM_BOT_TOKEN","TELEGRAM_CHAT_ID"}:
    raise SystemExit("invalid monitoring fields")
try:
    request=urllib.request.Request("https://api.telegram.org/bot"+v["TELEGRAM_BOT_TOKEN"]+"/getMe")
    with urllib.request.urlopen(request,timeout=15) as response:
        result=json.load(response)
    if result.get("ok") is not True:
        raise ValueError("invalid bot")
except Exception as exc:
    raise SystemExit("monitoring verification failed: "+type(exc).__name__)
os.makedirs("/etc/tradebot",mode=0o750,exist_ok=True)
fd=os.open("/etc/tradebot/shadow.env",os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
with os.fdopen(fd,"w") as out:
    for key in sorted(v):
        out.write(key+"="+v[key]+"\n")
    out.flush()
    os.fsync(out.fileno())
print("TELEGRAM_ENV_INSTALLED_GETME_VERIFIED_NO_MESSAGE_SENT")
'''


def main():
    values=dotenv_values(ROOT/".env")
    selected={key:str(values.get(key) or "").strip() for key in ("TELEGRAM_BOT_TOKEN","TELEGRAM_CHAT_ID")}
    if not re.fullmatch(r"[0-9]{6,}:[A-Za-z0-9_-]{20,}",selected["TELEGRAM_BOT_TOKEN"]) or not re.fullmatch(r"-?[0-9]+",selected["TELEGRAM_CHAT_ID"]):
        raise SystemExit("valid local monitoring token/chat required")
    target=json.loads((ROOT/"deploy/oracle_shadow_target.json").read_text(encoding="utf-8"))
    if (target["public_ip"],target["ssh_port"],target["ssh_username"])!=("129.159.25.138",48222,"ubuntu"):
        raise SystemExit("unexpected SSH target; review required")
    command=["ssh","-o","BatchMode=yes","-o","StrictHostKeyChecking=yes","-o","ConnectTimeout=15",
        "-i",target["private_key_path"],"-p",str(target["ssh_port"]),target["ssh_username"]+"@"+target["public_ip"],
        "sudo -n python3 -c "+shlex.quote(REMOTE)]
    result=subprocess.run(command,input=json.dumps(selected),text=True,capture_output=True,timeout=45)
    if result.returncode:
        # Do not relay arbitrary SSH/server errors that could quote input.
        raise SystemExit("Monitoring installation failed; existing file or remote verification must be checked. No service started.")
    print("TELEGRAM_ENV_INSTALLED_GETME_VERIFIED_NO_MESSAGE_SENT")


if __name__=="__main__": main()
