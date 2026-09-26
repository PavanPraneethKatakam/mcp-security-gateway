"""Generate a random API key and the configuration line for it.

    python scripts/create_api_key.py --name alice --role operator
    python scripts/create_api_key.py --name research-bot --role agent --agent-id research-agent --days 30

Prints the key ONCE (give it to the client; it is never stored) and the ``GATEWAY_API_KEYS`` entry
(name:role:sha256[:agent_id[:expires_unix]]) that contains only the key's SHA-256 digest.
"""

from __future__ import annotations

import argparse
import secrets
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.api.auth import ROLES, hash_key  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True)
    parser.add_argument("--role", required=True, choices=ROLES)
    parser.add_argument("--agent-id", default=None, help="bind an agent key to one agent identity")
    parser.add_argument("--days", type=float, default=None, help="expire the key after N days")
    args = parser.parse_args()
    if args.role == "agent" and not args.agent_id:
        parser.error("--agent-id is required for role 'agent'")

    key = "mcpg_" + secrets.token_urlsafe(32)
    expires = int(time.time() + args.days * 86400) if args.days else None
    entry = ":".join(x for x in [args.name, args.role, hash_key(key), args.agent_id or "",
                                 str(expires) if expires else ""]).rstrip(":")
    if expires and not args.agent_id:
        entry = f"{args.name}:{args.role}:{hash_key(key)}::{expires}"
    print(f"API key (shown once, give it to the client):\n  {key}\n")
    print(f"Add to GATEWAY_API_KEYS (comma-separated):\n  {entry}")


if __name__ == "__main__":
    main()
