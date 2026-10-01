"""Best-effort independent alert when the Telegram notifier service exits."""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from live_trading.core.reference_notifications import send
from live_trading.core.durable_storage import atomic_json_write


def main(argv=None) -> int:
    parser=argparse.ArgumentParser()
    parser.add_argument('--state-dir',required=True)
    args=parser.parse_args(argv)
    token,chat=os.environ.get('TELEGRAM_BOT_TOKEN'),os.environ.get('TELEGRAM_CHAT_ID')
    if not token or not chat:
        return 2
    root=Path(args.state_dir)
    marker=root/'notifier_failure_alert.json'
    now=time.time()
    bucket=int(now//1800)
    try:
        previous=json.loads(marker.read_text(encoding='utf-8')) if marker.exists() else {}
    except (OSError,ValueError,TypeError):
        previous={}
    if previous.get('bucket')==bucket:
        return 0
    result=send(token,chat,'TradeBOTU: Telegram notifier servisi durdu veya yeniden başlıyor; teslimat kuyruğu korunuyor. Sistem yalnız paper shadow modunda.')
    if isinstance(result,dict) and result.get('ok') is True:
        try:
            atomic_json_write(marker,{'bucket':bucket,'sent_at':now})
        except (OSError,TypeError,ValueError):
            pass
        return 0
    return 1


if __name__=='__main__':
    raise SystemExit(main())
