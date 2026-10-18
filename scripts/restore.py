"""List backups, or restore one into an empty directory and verify it.

    python scripts/restore.py --store URL                         # list backups
    python scripts/restore.py --store URL --id 20261018T020000Z --to /tmp/restore [--offbox AUDIT_URL]

Restoring never touches a running gateway's data: copy the verified files into place with the stack stopped
(docs/operations.md, "Restore").
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.ops.backup import RestoreError, list_backups, restore  # noqa: E402
from app.ops.objectstore import open_store  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--store", required=True)
    p.add_argument("--id")
    p.add_argument("--to", type=Path)
    p.add_argument("--offbox", help="audit container URL to cross-check the restored chain against")
    args = p.parse_args(argv)
    store = open_store(args.store)
    if not args.id:
        for backup_id in list_backups(store):
            print(backup_id)
        return 0
    if not args.to:
        p.error("--id needs --to")
    try:
        report = restore(store, args.id, args.to, open_store(args.offbox) if args.offbox else None)
    except (RestoreError, KeyError) as exc:
        print(f"restore FAILED: {exc}")
        return 1
    for problem in report["problems"]:
        print(f"PROBLEM: {problem}")
    rows = ", ".join(f"{t}={h['rows']}" for t, h in report["heads"]["tables"].items())
    print(f"restored {args.id} into {args.to}: {rows} — {'OK' if report['ok'] else 'FAILED'}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
