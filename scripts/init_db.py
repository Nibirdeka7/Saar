import asyncio
from pathlib import Path
import sys

import psycopg
from dotenv import load_dotenv
import os

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

load_dotenv(ROOT / '.env')
SCHEMA = ROOT / 'infra' / 'schema.sql'
REQUIRED = (
    'users',
    'documents',
    'feedback',
    'audit_events',
    'approvals',
    'chat_messages',
    'parent_chunks',
    'child_chunks',
)


def _install_procrastinate_schema():
    try:
        if sys.platform == 'win32':
            asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
        from worker.tasks import app as procrastinate_app

        async def _apply():
            async with procrastinate_app.open_async():
                await procrastinate_app.schema_manager.apply_schema_async()

        asyncio.run(_apply())
        print('Procrastinate Postgres schema verified/applied.')
    except Exception as exc:
        print(f'NOTE: Procrastinate schema step skipped or already applied: {exc}')


def _ensure_mongo_indexes():
    try:
        from app.db.mongo import ensure_indexes

        ok = asyncio.run(ensure_indexes())
        if ok:
            print('MongoDB Atlas indexes verified/created.')
        else:
            print('NOTE: MONGODB_URI not set; MongoDB index creation skipped.')
    except Exception as exc:
        print(f'NOTE: MongoDB index creation skipped: {exc}')


def main():
    url = os.getenv('DATABASE_URL', '').strip()
    if not url or 'YOUR_' in url or 'USERNAME:' in url:
        print('ERROR: Set a real DATABASE_URL in the project .env file.')
        return 1
    if not SCHEMA.is_file():
        print(f'ERROR: Schema not found: {SCHEMA}')
        return 1
    print('Connecting to PostgreSQL (credentials hidden)...')
    try:
        with psycopg.connect(url, connect_timeout=15) as conn:
            with conn.transaction():
                conn.execute(SCHEMA.read_text(encoding='utf-8'))
            with conn.cursor() as cur:
                cur.execute('SELECT current_database()')
                dbname = cur.fetchone()[0]
                for table in REQUIRED:
                    cur.execute('SELECT to_regclass(%s)', (f'public.{table}',))
                    if cur.fetchone()[0] is None:
                        raise RuntimeError(f'Missing table: {table}')
        print(f'SUCCESS: Database {dbname!r} initialized; verified {len(REQUIRED)} tables.')
        _install_procrastinate_schema()
        _ensure_mongo_indexes()
        print('You can safely rerun this script. Existing rows are preserved.')
        return 0
    except Exception as exc:
        print(f'ERROR: Database initialization failed: {type(exc).__name__}: {exc}')
        return 1


if __name__ == '__main__':
    sys.exit(main())
