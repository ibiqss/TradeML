"""Independent secret-bearing sender; strategy worker never needs the token."""
import argparse
import asyncio
import os
from pathlib import Path
from live_trading.core.runtime_store import RuntimeStore
from live_trading.core.reference_notifications import NotificationOutbox
from live_trading.core.reference_watchdog import inspect_worker


async def run(directory):
    token,chat=os.environ.get('TELEGRAM_BOT_TOKEN'),os.environ.get('TELEGRAM_CHAT_ID')
    if not token or not chat: raise RuntimeError('monitoring environment missing')
    root=Path(directory)
    owner=RuntimeStore(root/'notification_owner')
    owner.acquire_owner()
    try:
        outbox=NotificationOutbox(root/'notifications.sqlite3')
        outbox.recover_interrupted()
        while True:
            owner.heartbeat_owner()
            watchdog=inspect_worker(root,outbox)
            result=await asyncio.to_thread(outbox.deliver_one,token,chat)
            owner.set_health('RUNNING',payload=dict(last_delivery=result,watchdog=watchdog))
            await asyncio.sleep(2)
    finally: owner.release_owner()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--state-dir',required=True)
    args=parser.parse_args()
    asyncio.run(run(args.state_dir))


if __name__=='__main__': main()
