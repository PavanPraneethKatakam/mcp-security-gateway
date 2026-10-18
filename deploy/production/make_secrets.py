"""Generate the secrets for the production-style stack (never committed; see .gitignore).

    python deploy/production/make_secrets.py [--console-user operator]
    python deploy/production/make_secrets.py --upgrade   # existing deployment: add the keyring + users.acl

Writes, under deploy/production/:
  secrets/api_keys.json   key DIGESTS only (SHA-256), mounted into the gateway as a Docker secret (mode 644)
  secrets/credentials.txt the plaintext keys and the console password, printed nowhere else (mode 600)
  secrets/users.acl       Redis ACL: user "gateway" (the gateway, no admin commands) and user "ops" (rotation
                          only, REDIS_ADMIN_PASSWORD) as SHA-256 digests (mode 644)
  .env.production         approval keyring, Redis password, console login hash, console operator key

--upgrade keeps every existing secret: GATEWAY_APPROVAL_SECRET becomes keyring entry "default" (pending
approvals keep verifying), REDIS_ADMIN_PASSWORD is added if missing, and users.acl is rewritten from the
passwords in .env.production.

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


def write_acl(sdir: Path, redis_password: str, admin_password: str) -> None:
    template = (HERE / "redis-users.acl.template").read_text()
    acl = sdir / "users.acl"
    acl.write_text(template
                   .replace("{GATEWAY_REDIS_PASSWORD_SHA256}", hashlib.sha256(redis_password.encode()).hexdigest())
                   .replace("{OPS_REDIS_PASSWORD_SHA256}", hashlib.sha256(admin_password.encode()).hexdigest()))
    # A password digest, not the password; readable by the redis container user.
    os.chmod(acl, 0o644)


def read_env(path: Path) -> dict[str, str]:
    env: dict[str, str] = {}
    for line in path.read_text().splitlines():
        key, sep, value = line.partition("=")
        if sep and key.strip() and not key.lstrip().startswith("#"):
            env[key.strip()] = value.strip().strip("'\"")
    return env


def write_env(path: Path, env: dict[str, str]) -> None:
    # Single quotes: Compose takes the value literally (bcrypt hashes contain '$').
    path.write_text("".join(f"{k}='{v}'\n" for k, v in env.items()))
    os.chmod(path, 0o600)


def upgrade(sdir: Path, env_path: Path) -> None:
    """Move an existing deployment to the approval keyring and the Redis ACL user, keeping every secret."""
    if not env_path.exists():
        raise SystemExit(f"{env_path} does not exist; run without --upgrade first")
    env = read_env(env_path)
    if "GATEWAY_APPROVAL_SECRETS" not in env:
        old = env.pop("GATEWAY_APPROVAL_SECRET", None)
        if not old:
            raise SystemExit("no GATEWAY_APPROVAL_SECRET to migrate")
        env = {"GATEWAY_APPROVAL_SECRETS": f"default:{old}", **env}
    env.setdefault("REDIS_ADMIN_PASSWORD", secrets.token_hex(24))
    write_env(env_path, env)
    write_acl(sdir, env["REDIS_PASSWORD"], env["REDIS_ADMIN_PASSWORD"])
    print(f"upgraded {env_path} (approval keyring) and wrote {sdir / 'users.acl'}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--console-user", default="operator")
    p.add_argument("--force", action="store_true", help="overwrite existing secrets")
    p.add_argument("--upgrade", action="store_true", help="add the keyring and users.acl to an existing deployment")
    args = p.parse_args()
    sdir = HERE / "secrets"
    env_path = HERE / ".env.production"
    if args.upgrade:
        upgrade(sdir, env_path)
        return
    if env_path.exists() and not args.force:
        raise SystemExit(f"{env_path} exists; pass --force to rotate every secret")
    sdir.mkdir(mode=0o700, exist_ok=True)

    plain = {name: secrets.token_urlsafe(32) for name, _, _ in KEYS}
    entries = [{"name": n, "role": r, "key_sha256": hashlib.sha256(plain[n].encode()).hexdigest(),
                **({"agent_id": a} if a else {})} for n, r, a in KEYS]
    (sdir / "api_keys.json").write_text(json.dumps(entries, indent=2) + "\n")

    console_password = secrets.token_urlsafe(18)
    env = {
        "GATEWAY_APPROVAL_SECRETS": f"k1:{secrets.token_urlsafe(48)}",
        "REDIS_PASSWORD": secrets.token_hex(24),
        "REDIS_ADMIN_PASSWORD": secrets.token_hex(24),        # Redis user "ops": rotation only, never the gateway
        "CONSOLE_USER": args.console_user,
        "CONSOLE_PASSWORD_HASH": caddy_hash(console_password),
        "CONSOLE_OPERATOR_KEY": plain["console-operator"],
    }
    write_env(env_path, env)
    write_acl(sdir, env["REDIS_PASSWORD"], env["REDIS_ADMIN_PASSWORD"])
    creds = sdir / "credentials.txt"
    creds.write_text(f"console login: {args.console_user} / {console_password}\n"
                     + "".join(f"{n} ({r}{', ' + a if a else ''}): {plain[n]}\n" for n, r, a in KEYS))
    for f in (env_path, creds):
        os.chmod(f, 0o600)
    # Digests only (SHA-256 of random 256-bit keys, not reversible). World-readable so the gateway container,
    # which runs as uid 10001, can read the Docker secret bind mount on a Linux host.
    os.chmod(sdir / "api_keys.json", 0o644)
    os.chmod(sdir, 0o755)
    print(f"wrote {sdir / 'api_keys.json'} (digests), {sdir / 'users.acl'}, {env_path} and {creds} "
          "(plaintext, mode 600)")


if __name__ == "__main__":
    main()
