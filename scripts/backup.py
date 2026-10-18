"""Take one backup of the audit store (and optionally Redis) into an object store.

    python scripts/backup.py --store file:///backups --db data/audit_events.db
    python scripts/backup.py --store "$OPS_BACKUP_STORE_URL" --db /app/data/audit_events.db \\
        --redis-url redis://backup:PASS@redis:6379/0 --redis-dump-dir /redisdata
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.ops.backup import BackupError, run_backup  # noqa: E402
from app.ops.objectstore import StoreError, open_store  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--store", required=True)
    p.add_argument("--db", required=True, type=Path)
    p.add_argument("--redis-url")
    p.add_argument("--redis-dump-dir", type=Path)
    args = p.parse_args(argv)
    try:
        m = run_backup(args.db, open_store(args.store), time.time(), args.redis_url, args.redis_dump_dir)
    except (BackupError, StoreError, OSError, sqlite3.Error) as exc:
        print(f"backup FAILED: {exc}")
        return 1
    print(f"backup {m.backup_id}: " + ", ".join(f"{n} {f['size']} bytes" for n, f in m.files.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
