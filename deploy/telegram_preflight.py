"""Validate Telegram monitoring credentials without revealing secrets."""

from __future__ import annotations

import json
import os
import re
import sys
import argparse
from urllib.parse import urlencode
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify-chat",
        action="store_true",
        help="Require a recent message from TELEGRAM_CHAT_ID (one-time setup check)",
    )
    parser.add_argument(
        "--discover-chat",
        action="store_true",
        help="Print recent chat IDs seen by the bot (IDs only, no token)",
    )
    args = parser.parse_args()
    token = str(os.getenv("TELEGRAM_BOT_TOKEN", "")).strip().strip("\"'")
    chat_id = str(os.getenv("TELEGRAM_CHAT_ID", "")).strip().strip("\"'")
    if not re.fullmatch(r"[0-9]{6,}:[A-Za-z0-9_-]{20,}", token):
        print("TELEGRAM PREFLIGHT: invalid token format", file=sys.stderr)
        return 2
    if not re.fullmatch(r"-?[0-9]+", chat_id):
        print("TELEGRAM PREFLIGHT: invalid chat id format", file=sys.stderr)
        return 2

    request = Request(
        f"https://api.telegram.org/bot{token}/getMe",
        headers={"User-Agent": "tradebot-shadow-preflight/1"},
    )
    try:
        with urlopen(request, timeout=10) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (HTTPError, URLError, TimeoutError, OSError, ValueError) as exc:
        print(f"TELEGRAM PREFLIGHT: API request failed ({type(exc).__name__})", file=sys.stderr)
        return 3
    if not isinstance(payload, dict) or payload.get("ok") is not True:
        print("TELEGRAM PREFLIGHT: bot token rejected", file=sys.stderr)
        return 3

    username = str((payload.get("result") or {}).get("username", ""))
    if args.verify_chat or args.discover_chat:
        query = urlencode({"limit": 20, "allowed_updates": '["message"]'})
        updates_request = Request(
            f"https://api.telegram.org/bot{token}/getUpdates?{query}",
            headers={"User-Agent": "tradebot-shadow-preflight/1"},
        )
        try:
            with urlopen(updates_request, timeout=10) as response:
                updates = json.loads(response.read().decode("utf-8"))
        except (HTTPError, URLError, TimeoutError, OSError, ValueError) as exc:
            print(f"TELEGRAM PREFLIGHT: update request failed ({type(exc).__name__})", file=sys.stderr)
            return 4
        messages = [
            item
            for item in (updates.get("result", []) if isinstance(updates, dict) else [])
            if isinstance(item, dict) and isinstance(item.get("message"), dict)
        ]
        if args.discover_chat:
            chats: dict[str, str] = {}
            for item in messages:
                chat = (item.get("message") or {}).get("chat") or {}
                discovered = str(chat.get("id", ""))
                if discovered:
                    chats[discovered] = str(chat.get("username") or chat.get("first_name") or "")
            if not chats:
                print("TELEGRAM PREFLIGHT: no chats discovered", file=sys.stderr)
                return 5
            for discovered, label in sorted(chats.items()):
                print(f"chat_id={discovered} label={label or '<unnamed>'}")
            return 0
        matches = [item for item in messages if str((((item.get("message") or {}).get("chat") or {}).get("id", ""))) == chat_id]
        if not matches:
            print("TELEGRAM PREFLIGHT: no recent message from configured chat", file=sys.stderr)
            return 5
        print(f"TELEGRAM PREFLIGHT: OK bot={username or '<unnamed>'} chat_match=true")
        return 0
    print(f"TELEGRAM PREFLIGHT: OK bot={username or '<unnamed>'} chat_id_present=true")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
