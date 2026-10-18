"""Verify the off-box audit copy (and optionally the live gateway against it).

    python scripts/verify_offbox.py --store file:///path/or/https-SAS-URL-with-read+list
    python scripts/verify_offbox.py --store URL --live-url https://api.example --api-key-file key.txt

Exit code 0 when everything verifies, 1 otherwise. Problems are printed; credentials never are.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.ops.objectstore import open_store  # noqa: E402
from app.ops.verify import verify_offbox  # noqa: E402


def live_heads_client(base: str, key: str):
    def heads(at: str | None) -> dict:
        r = httpx.get(f"{base.rstrip('/')}/audit/heads", params={"at": at} if at else None,
                      headers={"Authorization": f"Bearer {key}"}, timeout=20)
        r.raise_for_status()
        return r.json()
    return heads


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--store", required=True, help="audit container URL holding audit/ and anchors/ (file:///... or https SAS URL with r+l)")
    p.add_argument("--live-url", help="gateway API base URL to compare the live chain with")
    p.add_argument("--api-key-file", help="file holding a viewer API key for --live-url")
    args = p.parse_args(argv)
    store = open_store(args.store)
    live = None
    if args.live_url:
        if not args.api_key_file:
            p.error("--live-url needs --api-key-file")
        live = live_heads_client(args.live_url, Path(args.api_key_file).read_text().strip())
    result = verify_offbox(store, live_heads=live)
    for epoch, tables in result.epochs.items():
        print(f"epoch {epoch}: " + ", ".join(f"{t}={n}" for t, n in tables.items()))
    for note in result.notes:
        print(f"note: {note}")
    for problem in result.problems:
        print(f"PROBLEM: {problem}")
    print("OK" if result.ok else "FAILED")
    return 0 if result.ok else 1


if __name__ == "__main__":
    sys.exit(main())
