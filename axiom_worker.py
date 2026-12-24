"""Persistent background worker draining due tasks from local/tasks.db."""

import argparse
from pathlib import Path
import sys
import time

from axiom_tasks import TaskQueue, notify_macos

DEFAULT_TASKS_DB = Path(__file__).resolve().parent / "local" / "tasks.db"


def run_once(queue, handler=None, max_retries=2, notify=True):
    """Process all currently due pending tasks with bounded retries."""
    processed = 0
    if handler is None and not notify:
        return 0
    for task in queue.due():
        tid = task["id"]
        title = task["title"]
        if not queue.claim(tid):
            continue
        ok = False
        last_err = ""
        for attempt in range(max_retries + 1):
            try:
                if handler is None:
                    if not notify_macos("Axiom Reminder", title):
                        raise RuntimeError("macOS rejected the notification")
                else:
                    handler(task)
                ok = True
                break
            except Exception as error:
                last_err = str(error)
                if attempt < max_retries:
                    time.sleep(0.05 * (attempt + 1))
        if ok:
            queue.finish(tid, "done")
            if notify and handler is not None:
                notify_macos("Axiom Task Done", title)
        elif handler is None:
            queue.finish(tid, "failed")
            print(f"Reminder {tid} failed. Check notification permissions before retrying.", file=sys.stderr)
        else:
            queue.finish(tid, "cancelled")
            if notify:
                notify_macos("Axiom Task Failed", f"{title}: {last_err[:120]}")
        processed += 1
    return processed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default=str(DEFAULT_TASKS_DB))
    parser.add_argument("--once", action="store_true", help="Process due tasks once and exit")
    parser.add_argument("--interval", type=int, default=30, help="Polling interval in seconds")
    args = parser.parse_args()

    queue = TaskQueue(args.db)
    if args.once:
        count = run_once(queue)
        print(f"Processed {count} due task(s).")
        return 0
    while True:
        run_once(queue)
        time.sleep(max(1, args.interval))


if __name__ == "__main__":
    raise SystemExit(main())
