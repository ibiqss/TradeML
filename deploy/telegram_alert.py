"""Send a rate-limited operational alert through the configured Telegram bot."""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("message")
    parser.add_argument("--cooldown-key", default="default")
    parser.add_argument("--cooldown-seconds", type=int, default=900)
    args = parser.parse_args()

    token = str(os.getenv("TELEGRAM_BOT_TOKEN", "")).strip().strip("\"'")
    chat_id = str(os.getenv("TELEGRAM_CHAT_ID", "")).strip().strip("\"'")
    if not re.fullmatch(r"[0-9]{6,}:[A-Za-z0-9_-]{20,}", token):
        print("telegram alert suppressed: invalid token format")
        return 2
    if not re.fullmatch(r"-?[0-9]+", chat_id):
        print("telegram alert suppressed: invalid chat id format")
        return 2

    marker_dir = Path("/opt/tradebot/run/telegram_alerts")
    marker_dir.mkdir(parents=True, exist_ok=True)
    marker = marker_dir / (re.sub(r"[^A-Za-z0-9_.-]", "_", args.cooldown_key) + ".json")
    now = time.time()
    try:
        previous = json.loads(marker.read_text(encoding="utf-8"))
        if now - float(previous.get("sent_at", 0.0)) < max(0, args.cooldown_seconds):
            print("telegram alert suppressed: cooldown")
            return 0
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        pass

    body = urlencode({"chat_id": chat_id, "text": f"🚨 TradeBOTU\n{args.message}"}).encode()
    request = Request(
        f"https://api.telegram.org/bot{token}/sendMessage",
        data=body,
        headers={"User-Agent": "tradebot-shadow-alert/1"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=10) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except Exception as exc:
        print(f"telegram alert failed: {exc}")
        return 3
    if not isinstance(payload, dict) or payload.get("ok") is not True:
        print("telegram alert failed: API rejected message")
        return 3
    marker.write_text(json.dumps({"sent_at": now}), encoding="utf-8")
    print("telegram alert sent")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
