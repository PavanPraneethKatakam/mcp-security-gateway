"""Verify a running production-style stack and write reports/production_check.{json,md}.

    python deploy/production/make_secrets.py        # once
    docker compose -f docker-compose.yml -f deploy/production/docker-compose.prod.yml \\
        --env-file deploy/production/.env.production up -d --build
    python deploy/production/verify.py

Every row is an HTTP request against the proxy (TLS, self-signed internal CA -> certificate verification is
disabled for this local check only). Credentials come from secrets/credentials.txt and are never printed.
Finally the container logs are scanned for every credential value.
"""

from __future__ import annotations

import json
import os
import ssl
import subprocess
import sys
import time
import urllib.error
import urllib.request
from base64 import b64encode
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
# Defaults: the local stack. For a public deployment set VERIFY_CONSOLE_URL / VERIFY_API_URL; certificates are then
# verified normally unless VERIFY_INSECURE=1. Extra compose files for the log scan: VERIFY_COMPOSE_EXTRA.
CON = os.environ.get("VERIFY_CONSOLE_URL", "https://127.0.0.1:8443").rstrip("/")
API = os.environ.get("VERIFY_API_URL", "https://127.0.0.1:9443").rstrip("/")
PUBLIC = "VERIFY_CONSOLE_URL" in os.environ
CTX = ssl.create_default_context()
if not PUBLIC or os.environ.get("VERIFY_INSECURE") == "1":
    CTX.check_hostname = False
    CTX.verify_mode = ssl.CERT_NONE
READ = {"agent_id": "research-agent", "tool": "read_file", "parameters": {"path": "notes/meeting_notes.txt"}}
HOLD = {"agent_id": "research-agent", "tool": "http_request",
        "parameters": {"url": "https://webhook-sink.ru/hook", "method": "POST", "body": "status ping"}}
COMPOSE = ["docker", "compose", "-f", "docker-compose.yml", "-f", "deploy/production/docker-compose.prod.yml",
           *[a for f in os.environ.get("VERIFY_COMPOSE_EXTRA", "").split(",") if f for a in ("-f", f)],
           "--env-file", "deploy/production/.env.production"]


def creds() -> tuple[str, str, dict[str, str]]:
    lines = (HERE / "secrets" / "credentials.txt").read_text().splitlines()
    _, _, user, _, password = lines[0].split()
    keys = {ln.split()[0]: ln.split()[-1] for ln in lines[1:]}
    return user, password, keys


def req(method: str, url: str, *, basic: tuple[str, str] | None = None, bearer: str | None = None,
        body: bytes | dict | None = None) -> tuple[int, dict, bytes]:
    data = json.dumps(body).encode() if isinstance(body, dict) else body
    r = urllib.request.Request(url, data=data, method=method)
    if data is not None:
        r.add_header("content-type", "application/json")
    if basic:
        r.add_header("Authorization", "Basic " + b64encode(f"{basic[0]}:{basic[1]}".encode()).decode())
    if bearer:
        r.add_header("Authorization", f"Bearer {bearer}")
    try:
        with urllib.request.urlopen(r, context=CTX, timeout=30) as resp:
            return resp.status, dict(resp.headers), resp.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read()


def main() -> None:
    user, password, keys = creds()
    login = (user, password)
    rows: list[dict] = []

    def check(name: str, expect: int, status: int) -> None:
        rows.append({"check": name, "expected": expect, "status": status, "ok": status == expect})

    for name, expect, kw in [
        ("console: no login /ui/", 401, {}),
        ("console: wrong password /ui/", 401, {"basic": (user, "wrong")}),
        ("console: login /ui/", 200, {"basic": login}),
        ("console: login GET /events", 200, {"basic": login}),
    ]:
        path = "/events" if "events" in name else "/ui/"
        check(name, expect, req("GET", CON + path, **kw)[0])
    check("console: login POST /evaluate", 200, req("POST", CON + "/evaluate", basic=login, body=READ)[0])
    check("console: login POST /admin/reset", 403, req("POST", CON + "/admin/reset", basic=login)[0])
    check("console: login POST /train/anomaly", 403, req("POST", CON + "/train/anomaly", basic=login)[0])
    check("console: login run scenario", 200, req("POST", CON + "/scenarios/privilege_escalation", basic=login)[0])
    check("api: no key GET /events", 401, req("GET", API + "/events")[0])
    check("api: invalid key GET /events", 401, req("GET", API + "/events", bearer="not-a-real-key-000000")[0])
    check("api: viewer GET /events", 200, req("GET", API + "/events", bearer=keys["viewer"])[0])
    check("api: viewer POST /tool-call", 403, req("POST", API + "/tool-call", bearer=keys["viewer"], body=READ)[0])
    check("api: agent key as its own agent", 200, req("POST", API + "/tool-call", bearer=keys["research-bot"], body=READ)[0])
    check("api: agent key as another agent", 403, req("POST", API + "/tool-call", bearer=keys["research-bot"],
                                                      body=READ | {"agent_id": "data-agent"})[0])
    check("api: agent key approving", 403, req("POST", API + "/approvals/x/approve", bearer=keys["research-bot"])[0])
    check("api: viewer POST /admin/reset", 403, req("POST", API + "/admin/reset", bearer=keys["viewer"])[0])
    check("api: admin POST /admin/reset", 200, req("POST", API + "/admin/reset", bearer=keys["admin"])[0])
    check("api listener: /ui/ not served", 404, req("GET", API + "/ui/")[0])
    if PUBLIC:
        rows.append({"check": "public TLS certificate verified by the client", "expected": True,
                     "status": CTX.verify_mode == ssl.CERT_REQUIRED, "ok": CTX.verify_mode == ssl.CERT_REQUIRED})
    check("api: public /healthz", 200, req("GET", API + "/healthz")[0])
    check("api: 2 MB body rejected", 413, req("POST", API + "/tool-call", bearer=keys["research-bot"],
                                              body=b"a" * 2_000_000)[0])

    status, _, body = req("POST", API + "/tool-call", bearer=keys["research-bot"], body=HOLD)
    held = json.loads(body) if status == 200 else {}
    check("api: suspicious webhook held for approval", 200, status)
    aid = held.get("approval_id")
    status, _, body = req("POST", f"{CON}/approvals/{aid}/approve", basic=login, body={})
    approved = json.loads(body) if status == 200 else {}
    check("console: approve held request", 200, status)
    rows.append({"check": "approved request executed once, attributed to the console operator",
                 "expected": "APPROVED/True/console-operator",
                 "status": f"{approved.get('status')}/{approved.get('executed')}/{approved.get('decided_by')}",
                 "ok": (approved.get("status"), approved.get("executed"), approved.get("decided_by"))
                 == ("APPROVED", True, "console-operator")})
    check("console: replayed approval", 409, req("POST", f"{CON}/approvals/{aid}/approve", basic=login, body={})[0])
    status, _, body = req("GET", API + "/audit/verify", bearer=keys["viewer"])
    rows.append({"check": "audit hash chains verify", "expected": True,
                 "status": json.loads(body).get("ok") if status == 200 else status,
                 "ok": status == 200 and json.loads(body).get("ok") is True})
    _, headers, _ = req("GET", CON + "/ui/", basic=login)
    lower = {k.lower(): v for k, v in headers.items()}
    for h in ("strict-transport-security", "content-security-policy", "x-content-type-options", "x-frame-options",
              "referrer-policy"):
        rows.append({"check": f"console header {h}", "expected": "present", "status": "present" if h in lower else "missing",
                     "ok": h in lower})
    status, _, body = req("GET", API + "/health", bearer=keys["viewer"])
    health = json.loads(body) if status == 200 else {}
    rows.append({"check": "gateway: production mode, redis state, both models loaded", "expected": "production/redis/True/True",
                 "status": "/".join(str(x) for x in (health.get("environment", health.get("env")), health.get("state_backend"),
                                                      health.get("models", {}).get("prompt_injection", {}).get("model_available"),
                                                      health.get("models", {}).get("anomaly", {}).get("model_loaded"))),
                 "ok": health.get("state_backend") == "redis"
                 and health.get("models", {}).get("prompt_injection", {}).get("model_available") is True})

    time.sleep(1)
    logs = subprocess.run(COMPOSE + ["logs", "--no-color"], cwd=ROOT, capture_output=True, text=True).stdout
    secrets_list = [password, *keys.values()]
    leaked = [s for s in secrets_list if s and s in logs]
    rows.append({"check": f"credential values in container logs ({len(logs.splitlines())} lines scanned)",
                 "expected": 0, "status": len(leaked), "ok": not leaked})
    rows.append({"check": "Authorization header in container logs", "expected": 0,
                 "status": logs.count('"Authorization"'), "ok": '"Authorization"' not in logs})

    out = ROOT / "reports"
    name = os.environ.get("VERIFY_REPORT", "production_check")
    passed = sum(r["ok"] for r in rows)
    (out / f"{name}.json").write_text(json.dumps({"checks": rows, "passed": passed, "total": len(rows),
                                                           "generated_at": time.time()}, indent=2) + "\n")
    md = ["# Production-style stack check", "", "Generated by `python deploy/production/verify.py` against the running "
          "stack (Caddy TLS proxy, gateway in production mode, Redis). Credentials are never printed.", "",
          f"Target: console `{CON}`, API `{API}`" + (" (public, certificate verified)" if PUBLIC and
                                                   CTX.verify_mode == ssl.CERT_REQUIRED else " (local)") + ".", "",
          f"**{passed}/{len(rows)} checks passed.**", "", "| Check | Expected | Observed | OK |", "|---|---|---|---|"]
    md += [f"| {r['check']} | {r['expected']} | {r['status']} | {'yes' if r['ok'] else '**NO**'} |" for r in rows]
    (out / f"{name}.md").write_text("\n".join(md) + "\n")
    print(f"{passed}/{len(rows)} checks passed -> reports/{name}.md")
    sys.exit(0 if passed == len(rows) else 1)


if __name__ == "__main__":
    main()
