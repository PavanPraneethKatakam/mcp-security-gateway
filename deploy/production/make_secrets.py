"""Generate the secrets for the production-style stack (never committed; see .gitignore).

    python deploy/production/make_secrets.py [--console-user operator]

Writes, under deploy/production/:
  secrets/api_keys.json   key DIGESTS only (SHA-256), mounted into the gateway as a Docker secret (mode 644)
  secrets/credentials.txt the plaintext keys and the console password, printed nowhere else (mode 600)
  .env.production         approval secret, Redis password, console login hash, console operator key

Keys: console-operator (used by the proxy for the web console), admin, research-bot (agent bound to
research-agent), data-bot (agent bound to data-agent), viewer. The console password is hashed with
bcrypt by Caddy itself (docker run caddy hash-password), so no hashing library is needed here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import secrets
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
KEYS = [("console-operator", "operator", None), ("admin", "admin", None), ("viewer", "viewer", None),
        ("research-bot", "agent", "research-agent"), ("data-bot", "agent", "data-agent")]


def caddy_hash(password: str) -> str:
    out = subprocess.run(["docker", "run", "--rm", "caddy:2-alpine", "caddy", "hash-password", "--plaintext", password],
                         check=True, capture_output=True, text=True)
    return out.stdout.strip()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--console-user", default="operator")
    p.add_argument("--force", action="store_true", help="overwrite existing secrets")
    args = p.parse_args()
    sdir = HERE / "secrets"
    env_path = HERE / ".env.production"
    if env_path.exists() and not args.force:
        raise SystemExit(f"{env_path} exists; pass --force to rotate every secret")
    sdir.mkdir(mode=0o700, exist_ok=True)

    plain = {name: secrets.token_urlsafe(32) for name, _, _ in KEYS}
    entries = [{"name": n, "role": r, "key_sha256": hashlib.sha256(plain[n].encode()).hexdigest(),
                **({"agent_id": a} if a else {})} for n, r, a in KEYS]
    (sdir / "api_keys.json").write_text(json.dumps(entries, indent=2) + "\n")

    console_password = secrets.token_urlsafe(18)
    env = {
        "GATEWAY_APPROVAL_SECRET": secrets.token_urlsafe(48),
        "REDIS_PASSWORD": secrets.token_hex(24),
        "CONSOLE_USER": args.console_user,
        "CONSOLE_PASSWORD_HASH": caddy_hash(console_password),
        "CONSOLE_OPERATOR_KEY": plain["console-operator"],
    }
    # Single quotes: Compose takes the value literally (bcrypt hashes contain '$').
    env_path.write_text("".join(f"{k}='{v}'\n" for k, v in env.items()))
    creds = sdir / "credentials.txt"
    creds.write_text(f"console login: {args.console_user} / {console_password}\n"
                     + "".join(f"{n} ({r}{', ' + a if a else ''}): {plain[n]}\n" for n, r, a in KEYS))
    for f in (env_path, creds):
        os.chmod(f, 0o600)
    # Digests only (SHA-256 of random 256-bit keys, not reversible). World-readable so the gateway container,
    # which runs as uid 10001, can read the Docker secret bind mount on a Linux host.
    os.chmod(sdir / "api_keys.json", 0o644)
    os.chmod(sdir, 0o755)
    print(f"wrote {sdir / 'api_keys.json'} (digests), {env_path} and {creds} (plaintext, mode 600)")


if __name__ == "__main__":
    main()
