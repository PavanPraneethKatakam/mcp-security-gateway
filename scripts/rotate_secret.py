"""Rotate gateway secrets without downtime (docs/operations-rotation.md).

    rotate_secret.py approval add    [--kid KID] --out FILE       # new current key, old keys kept for verification
    rotate_secret.py approval retire --kid KID --out FILE [--check] [--force]
    rotate_secret.py apikey add      --file keys.json --name N --role R [--agent-id A] [--owner O] [--days D]
    rotate_secret.py apikey retire   --file keys.json --name N

Current approval secrets are read from GATEWAY_APPROVAL_SECRETS / GATEWAY_APPROVAL_SECRET, never from the command
line. New values are written to --out with mode 0600 and never printed. New API keys are printed once.
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.api.auth import hash_key, parse_keys  # noqa: E402
from app.gateway.keyring import DEFAULT_KID, Keyring  # noqa: E402


def _current() -> Keyring:
    if os.environ.get("GATEWAY_APPROVAL_SECRETS"):
        return Keyring.parse(os.environ["GATEWAY_APPROVAL_SECRETS"])
    if os.environ.get("GATEWAY_APPROVAL_SECRET"):
        return Keyring.single(os.environ["GATEWAY_APPROVAL_SECRET"])
    raise SystemExit("set GATEWAY_APPROVAL_SECRETS or GATEWAY_APPROVAL_SECRET in the environment")


def _write(path: Path, ring: Keyring) -> None:
    value = ",".join(f"{k}:{s}" for k, s in ring.entries)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(f"GATEWAY_APPROVAL_SECRETS={value}\n")
    os.chmod(path, 0o600)


def _pending_by_kid(kid: str) -> int:
    from app.config import get_settings
    from app.gateway.state import build_state_store
    from app.mcp.schemas import ApprovalStatus

    s = get_settings()
    if s.state_backend not in ("sqlite", "redis"):
        raise SystemExit("--check needs the gateway's shared state backend (GATEWAY_STATE_BACKEND=sqlite|redis and "
                         "its path/URL); run it inside the gateway container: docker compose ... exec gateway "
                         "python scripts/rotate_secret.py approval retire --kid KID --check --out FILE")
    store = build_state_store(s.state_backend, s.state_db_file, _current(), s.is_production,
                              redis_url=s.redis_url, redis_prefix=s.redis_prefix)
    return sum(1 for r in store.list_approvals()
               if r.status == ApprovalStatus.PENDING and (r.key_id or DEFAULT_KID) == kid)


def approval(args: argparse.Namespace) -> None:
    ring = _current()
    if args.action == "add":
        kid = args.kid or time.strftime("k%Y%m%d%H%M%S")
        if kid in ring.kids:
            raise SystemExit(f"kid {kid!r} already exists")
        new = Keyring(((kid, secrets.token_urlsafe(48)), *ring.entries))
        _write(Path(args.out), new)
        print(f"new current key {kid}; kept {', '.join(ring.kids)}. Deploy {args.out}, then retire old keys "
              f"after the approval TTL.")
        return
    if args.kid == ring.current_kid:
        raise SystemExit("refusing to retire the current key; add a new key first")
    if args.kid not in ring.kids:
        raise SystemExit(f"kid {args.kid!r} is not in the keyring")
    if args.check:
        n = _pending_by_kid(args.kid)
        if n and not args.force:
            raise SystemExit(f"{n} pending approval(s) still use {args.kid}; wait for them or pass --force")
    _write(Path(args.out), Keyring(tuple(e for e in ring.entries if e[0] != args.kid)))
    print(f"retired {args.kid}; deploy {args.out}")


def apikey(args: argparse.Namespace) -> None:
    path = Path(args.file)
    data = json.loads(path.read_text()) if path.exists() else []
    if args.action == "add":
        if any(d.get("name") == args.name for d in data):
            raise SystemExit(f"key {args.name!r} exists; add a new name and retire the old one after the overlap")
        token = secrets.token_urlsafe(32)
        now = time.time()
        entry = {"name": args.name, "role": args.role, "key_sha256": hash_key(token)}
        if args.agent_id:
            entry["agent_id"] = args.agent_id
        if args.owner:
            entry["owner"] = args.owner
        if args.days:
            entry["expires_at"] = int(now + args.days * 86400)
        if args.not_before_days:
            entry["not_before"] = int(now + args.not_before_days * 86400)
        data.append(entry)
    else:
        data = [d for d in data if d.get("name") != args.name]
    text = json.dumps(data, indent=2) + "\n"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text)
    try:
        parse_keys("", tmp)                               # validate before touching the live file
    finally:
        tmp.unlink(missing_ok=True)
    # Rewrite in place (same inode): Docker file secrets are bind mounts pinned to the inode, so a replaced file
    # would never reach the running gateway. The gateway re-reads the file within 5 s.
    with open(path, "r+" if path.exists() else "w") as f:
        f.seek(0)
        f.write(text)
        f.truncate()
        f.flush()
        os.fsync(f.fileno())
    if args.action == "add":
        print(f"added {args.name}; the key is shown once:")
        print(token)
    else:
        print(f"retired {args.name}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="secret", required=True)
    a = sub.add_parser("approval")
    a.add_argument("action", choices=["add", "retire"])
    a.add_argument("--kid")
    a.add_argument("--out", required=True)
    a.add_argument("--check", action="store_true")
    a.add_argument("--force", action="store_true")
    k = sub.add_parser("apikey")
    k.add_argument("action", choices=["add", "retire"])
    k.add_argument("--file", required=True)
    k.add_argument("--name", required=True)
    k.add_argument("--role", choices=["viewer", "operator", "admin", "agent"])
    k.add_argument("--agent-id")
    k.add_argument("--owner")
    k.add_argument("--days", type=int, default=0)
    k.add_argument("--not-before-days", type=int, default=0)
    args = p.parse_args(argv)
    if args.secret == "approval":
        if args.action == "retire" and not args.kid:
            p.error("approval retire needs --kid")
        approval(args)
    else:
        if args.action == "add" and not args.role:
            p.error("apikey add needs --role")
        apikey(args)


if __name__ == "__main__":
    main()
