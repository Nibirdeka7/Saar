"""Native CLI runner for the Procrastinate background worker (no Docker / Redis)."""
import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from worker.queue import app


def main():
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    print("Starting SAAR v3 Procrastinate worker on queue 'ingest'...")
    app.run_worker(queues=["ingest"])


if __name__ == "__main__":
    main()
