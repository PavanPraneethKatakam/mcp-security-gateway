# Adaptive MCP Security Gateway — Secret Rotation Runbook

This runbook covers rotating every secret the production-style stack uses: the approval keyring, API keys, the Redis password, the oauth2-proxy OIDC client and cookie secrets, and the break-glass admin key. Run every command from the repository root, on the host that runs the stack, with `deploy/production/.env.production` and `deploy/production/secrets/` present. No secret is passed as a command-line argument (arguments are visible to every user of the host in the process list); passwords for `redis-cli` go through stdin. Temporary files go in the git-ignored `deploy/production/secrets/` directory. Nothing else takes a secret on the command line: `rotate_secret.py` reads the current approval keyring from `GATEWAY_APPROVAL_SECRETS` in the environment, writes new values to a `--out` file with mode 0600, and prints only what it changed. The CLI cannot write the audit log — copy its output into the change ticket; the gateway side of each change (keyring loads, reload failures, admin requests) appears in the audit log itself. Back up the file you are about to edit before you start.

| Secret | Where it lives | Rotated with | Downtime |
|---|---|---|---|
| Approval keyring | `GATEWAY_APPROVAL_SECRETS` in `deploy/production/.env.production`, read by the gateway at start | `rotate_secret.py approval add` / `retire`, then `up -d gateway` | Gateway restart (seconds); pending approvals keep working |
| API keys | `deploy/production/secrets/api_keys.json` (Docker secret, digests only) | `rotate_secret.py apikey add` / `retire` | None (hot reload ≤ 5 s) |
| Redis password | `REDIS_PASSWORD` (user `gateway`) and `REDIS_ADMIN_PASSWORD` (user `ops`, rotation only) in `.env.production`, SHA-256 digests in `deploy/production/secrets/users.acl` | `ACL SETUSER`, env edit, gateway restart, `make_secrets.py --upgrade` | Gateway restart (seconds) |
| OIDC client secret | Docker secret file used by oauth2-proxy (`deploy/production/docker-compose.oidc.yml`) | IdP side, secret file, `up -d oauth2-proxy` | oauth2-proxy restart (seconds) |
| OIDC cookie secret | `OAUTH2_PROXY_COOKIE_SECRET` in `.env.production` (oauth2-proxy) | Env edit, `up -d oauth2-proxy` | Everyone is signed out once |
| Break-glass admin key | Offline store; digest in `api_keys.json` | `rotate_secret.py apikey add` / `retire` | None (hot reload ≤ 5 s) |

## 1. Approval keyring

Rotate the keys that sign approval records by adding a new current key, waiting out the approval TTL, then retiring the old key.

1. Load the current secrets into the shell (the CLI reads the keyring from the environment, never from the command line) and back up the env file.

   ```sh
   set -a; . deploy/production/.env.production; set +a
   cp -p deploy/production/.env.production \
     deploy/production/.env.production.bak.$(date +%Y%m%dT%H%M%S)
   ```

   Expected: `GATEWAY_APPROVAL_SECRETS` is set in your shell (`[ -n "$GATEWAY_APPROVAL_SECRETS" ] && echo ok`) and a mode-600 backup exists.

2. Create a new current key.

   ```sh
   python scripts/rotate_secret.py approval add --out deploy/production/secrets/approval-next.env
   ```

   Expected: the CLI prints `new current key kYYYYmmddHHMMSS; kept <old kids>`. `deploy/production/secrets/approval-next.env` is mode 0600 and holds a single `GATEWAY_APPROVAL_SECRETS=` line; no secret is printed.

3. Merge the new keyring into the env file and deploy the gateway.

   ```sh
   grep -v '^GATEWAY_APPROVAL_SECRETS=' deploy/production/.env.production > deploy/production/secrets/env.base
   cat deploy/production/secrets/env.base deploy/production/secrets/approval-next.env > deploy/production/.env.production
   chmod 600 deploy/production/.env.production
   rm -f deploy/production/secrets/env.base deploy/production/secrets/approval-next.env
   docker compose -f docker-compose.yml -f deploy/production/docker-compose.prod.yml --env-file deploy/production/.env.production up -d gateway
   ```

   Expected: the gateway restarts and the audit log shows `approval_keyring_loaded` at startup with kid names only — the new kid first, the old kids after it. Pending approvals signed with the old kid still verify, because old keys are kept for verification.

4. Wait longer than the approval TTL before retiring anything, so no approval signed with the old kid is still pending.

   ```sh
   grep -A2 '^approvals:' config/policy.yaml   # ttl_seconds: 900 shipped
   sleep 960
   ```

   Expected: the TTL shown matches `approvals.ttl_seconds` and that time has passed. The `--check` flag in the next step is the authoritative guard.

5. Check for pending approvals that still use the old kid — inside the gateway container, which has the shared state backend (on the host `--check` refuses to run, because it would only see an empty in-memory store) — then retire it on the host.

   ```sh
   docker compose -f docker-compose.yml -f deploy/production/docker-compose.prod.yml --env-file deploy/production/.env.production \
     exec gateway python scripts/rotate_secret.py approval retire --kid <old-kid> --check --out /tmp/check.env
   set -a; . deploy/production/.env.production; set +a
   python scripts/rotate_secret.py approval retire --kid <old-kid> --out deploy/production/secrets/approval-next.env
   ```

   Expected: the container run prints `retired <old-kid>` (its output file stays in the container and is discarded); the host run writes the new keyring. If any approval still pending is signed with that kid, the container run refuses with `N pending approval(s) still use <old-kid>`: wait for them to be resolved or expire. Records whose TTL has passed do not count (the gateway sweeps them at startup too). If you deploy anyway, the gateway refuses to start until those records expire, or with `GATEWAY_APPROVAL_ALLOW_ORPHANED=true` (they then fail closed).

6. Merge and deploy again.

   ```sh
   grep -v '^GATEWAY_APPROVAL_SECRETS=' deploy/production/.env.production > deploy/production/secrets/env.base
   cat deploy/production/secrets/env.base deploy/production/secrets/approval-next.env > deploy/production/.env.production
   chmod 600 deploy/production/.env.production
   rm -f deploy/production/secrets/env.base deploy/production/secrets/approval-next.env
   docker compose -f docker-compose.yml -f deploy/production/docker-compose.prod.yml --env-file deploy/production/.env.production up -d gateway
   ```

   Expected: `approval_keyring_loaded` lists only the kids that remain, and no approval verification fails.

**Roll back:** copy the newest `.env.production.bak.*` back over `deploy/production/.env.production` and re-run the compose `up -d gateway` command — up to step 5 this restores the previous keyring with no loss, because the old kid was never removed. If you retired a kid with `--force` while pending approvals still used it, the gateway refuses to start; restore the backup so that kid is in `GATEWAY_APPROVAL_SECRETS` again. Setting `GATEWAY_APPROVAL_ALLOW_ORPHANED=true` lets the gateway start with such approvals, but they can no longer be verified: use it only as a break-glass measure while you clear the stale rows, then unset it.

## 2. API keys

Replace an API key with a new one under a new name, switch the client over, then retire the old name.

1. Back up the key file, then add a new key under a name that is not in use yet.

   ```sh
   cp -p deploy/production/secrets/api_keys.json deploy/production/secrets/api_keys.json.bak
   python scripts/rotate_secret.py apikey add \
     --file deploy/production/secrets/api_keys.json \
     --name research-bot-2 --role agent --agent-id research-agent \
     --owner alice --not-before-days 0
   ```

   Expected: the CLI validates the new file before replacing the live one, then prints `added research-bot-2; the key is shown once:` and the token. Copy the token now — it is stored nowhere. `apikey add` refuses a name that already exists, which is what forces the overlap.

2. Hand the key to the client owner and wait until the client is using it.

   Expected: the gateway hot-reloads `api_keys.json` within 5 s of the write — no restart and no dropped requests; the new key is accepted while the old key still works. If the file you wrote is broken, the gateway keeps the previous keys and records `config_reload_failed` in the audit log, so nobody is locked out but the new key will not work until the file is fixed.

3. Retire the old name once the client is confirmed on the new key.

   ```sh
   python scripts/rotate_secret.py apikey retire \
     --file deploy/production/secrets/api_keys.json --name research-bot
   ```

   Expected: `retired research-bot`; within 5 s requests with the old key are rejected. No restart. The CLI rewrites the file in place: the key file reaches the container as a single-file bind mount, which keeps showing the old content if the file is replaced by a new one (as editors that save via rename do). Edit it only with the CLI, or restart the gateway after a manual edit.

4. Confirm the old key is refused (do not skip this after a revocation):

   ```sh
   read -rsp 'old key: ' OLD_KEY; echo
   printf 'header = "Authorization: Bearer %s"\n' "$OLD_KEY" | curl -sk -o /dev/null -w '%{http_code}\n' -K - https://127.0.0.1:9443/events
   unset OLD_KEY
   ```

   Expected: `401`.

5. Watch for expiry warnings on keys created with `--days`.

   Expected: the gateway audits `credential_expiring` 14 days before a key's expiry; when that appears for a name, start again at step 1 for that name.

**Roll back:** restore `deploy/production/secrets/api_keys.json.bak` (taken in step 1) and the hot reload applies it within 5 s. Retiring a premature new name is also safe while the old one is still valid — retire it with the step 3 command and keep the client on the old key. Once a name is retired its token cannot be recovered, so do step 3 only after the client is confirmed on the new key; if you retire too early, add a fresh name and hand over the new token.

## 3. Redis password

Change the password of the Redis ACL user `gateway` with both passwords valid during the swap, then make the change survive a Redis restart. The change is made as the Redis admin user `ops` (`REDIS_ADMIN_PASSWORD` in `.env.production`): the `gateway` user has no admin commands and cannot change its own password. `ops` is used only for rotation and is never given to the gateway. Rotate `ops` itself the same way (`ACL SETUSER ops >NEW` / `<OLD`, update `REDIS_ADMIN_PASSWORD`, `--upgrade`); no restart is needed for it.

1. Load the current secrets, keep the old password, and generate the new one in a variable.

   ```sh
   set -a; . deploy/production/.env.production; set +a
   export REDIS_OLD_PASSWORD="$REDIS_PASSWORD"
   export REDIS_NEW_PASSWORD="$(python -c 'import secrets; print(secrets.token_hex(24))')"
   cp -p deploy/production/.env.production \
     deploy/production/.env.production.bak.$(date +%Y%m%dT%H%M%S)
   ```

   Expected: `echo ${#REDIS_NEW_PASSWORD}` prints 48; the backup exists with mode 600.

2. Add the new password to the ACL. The old one stays valid, so both work.

   ```sh
   printf 'AUTH ops %s\nACL SETUSER gateway >%s\n' "$REDIS_ADMIN_PASSWORD" "$REDIS_NEW_PASSWORD" \
     | docker compose -f docker-compose.yml -f deploy/production/docker-compose.prod.yml \
         --env-file deploy/production/.env.production exec -T redis redis-cli
   ```

   (`printf` is a shell builtin, so neither password appears in the process list.)

   Expected: `OK` twice (AUTH, then ACL SETUSER), and both passwords now authenticate.

3. Put the new password into the env file (single-quoted, as Compose expects), without putting it in the command line.

   ```sh
   python - <<'PY'
   import os, pathlib
   p = pathlib.Path("deploy/production/.env.production")
   lines = [l for l in p.read_text().splitlines() if not l.startswith("REDIS_PASSWORD=")]
   lines.append("REDIS_PASSWORD='%s'" % os.environ["REDIS_NEW_PASSWORD"])
   p.write_text("\n".join(lines) + "\n")
   PY
   chmod 600 deploy/production/.env.production
   ```

   Expected: `grep '^REDIS_PASSWORD=' deploy/production/.env.production` shows the new value and the file is mode 600.

4. Restart the gateway so it reconnects with the new URL.

   ```sh
   docker compose -f docker-compose.yml -f deploy/production/docker-compose.prod.yml --env-file deploy/production/.env.production up -d gateway
   ```

   Expected: the gateway restarts (it does not re-read `GATEWAY_REDIS_URL` at runtime, so a restart is required) and becomes healthy; approvals and state are still readable.

5. Verify with the new password, then remove the old one.

   ```sh
   printf 'AUTH ops %s\nACL SETUSER gateway <%s\n' "$REDIS_ADMIN_PASSWORD" "$REDIS_OLD_PASSWORD" \
     | docker compose -f docker-compose.yml -f deploy/production/docker-compose.prod.yml \
         --env-file deploy/production/.env.production exec -T redis redis-cli
   ```

   Expected: `OK` twice; the old password no longer authenticates. The gateway is unaffected because it already uses the new one.

6. Regenerate `users.acl` and recreate Redis so a Redis restart keeps the new password.

   ```sh
   python deploy/production/make_secrets.py --upgrade
   docker compose -f docker-compose.yml -f deploy/production/docker-compose.prod.yml --env-file deploy/production/.env.production up -d redis
   unset REDIS_NEW_PASSWORD REDIS_OLD_PASSWORD
   ```

   Expected: `--upgrade` keeps every existing secret, rewrites `deploy/production/secrets/users.acl` from `REDIS_PASSWORD` and `REDIS_ADMIN_PASSWORD` in `.env.production`, and prints the env and ACL paths. Redis restarts with the new password in its environment (the healthcheck uses it), comes up healthy, and the gateway reconnects.

**Roll back:** before step 5 the old password is still valid, so restoring the backup env file and re-running `up -d gateway` puts the stack back as it was. After step 5, re-add the old password the same way as step 2 (`ACL SETUSER gateway >OLD`, still in `$REDIS_OLD_PASSWORD` or in the backup env file), restore `REDIS_PASSWORD` in the env file, and restart the gateway. Never restore an old `users.acl` without restoring the matching `REDIS_PASSWORD`: Redis starts from the ACL file, and a mismatch locks the gateway out.

## 4. OIDC client and cookie secrets

Rotate the oauth2-proxy OIDC client secret and, separately, the cookie secret that signs every session.

1. At the IdP, add a second client secret for the gateway client and keep both active if the IdP supports it; if it supports only one, plan for sign-ins to fail briefly between the two changes.

   Expected: both secrets are listed as valid for the client.

2. Replace the Docker secret file the OIDC overlay mounts for the client secret (`deploy/production/secrets/oidc_client_secret`, mounted by `deploy/production/docker-compose.oidc.yml`).

   ```sh
   read -rsp 'new OIDC client secret: ' OIDC_CLIENT_SECRET; echo
   umask 077
   printf '%s' "$OIDC_CLIENT_SECRET" > deploy/production/secrets/oidc_client_secret
   unset OIDC_CLIENT_SECRET
   chmod 600 deploy/production/secrets/oidc_client_secret
   ```

   Expected: the file is replaced with mode 600 and no trailing newline (`wc -c` matches the secret length).

3. Restart oauth2-proxy with the OIDC overlay.

   ```sh
   docker compose -f docker-compose.yml -f deploy/production/docker-compose.prod.yml -f deploy/production/docker-compose.oidc.yml --env-file deploy/production/.env.production up -d oauth2-proxy
   ```

   Expected: the proxy restarts, existing sessions keep working, and new sign-ins use the new client secret.

4. Remove the old client secret at the IdP once sign-ins succeed.

5. Rotate the cookie secret: replace `OAUTH2_PROXY_COOKIE_SECRET` in `.env.production` with 32 new random bytes (base64), then restart oauth2-proxy with the step 3 command. (The oauth2-proxy image has no shell and v7.6 documents no cookie-secret file flag, so this secret lives in the mode-600 env file.)

   ```sh
   python - <<'PY'
   import base64, os, pathlib
   p = pathlib.Path("deploy/production/.env.production")
   new = base64.urlsafe_b64encode(os.urandom(32)).decode()
   lines = [l for l in p.read_text().splitlines() if not l.startswith("OAUTH2_PROXY_COOKIE_SECRET=")]
   p.write_text("\n".join(lines + [f"OAUTH2_PROXY_COOKIE_SECRET='{new}'"]) + "\n")
   PY
   chmod 600 deploy/production/.env.production
   ```

   Expected: everyone is signed out once and must sign in again; the gateway is not restarted and no data is lost.

**Roll back:** write the previous value back (client secret file, or `OAUTH2_PROXY_COOKIE_SECRET` from the env backup) and restart oauth2-proxy with the step 3 command. Keep the old client secret active at the IdP until step 4, so a rollback is just a file restore and a restart. Undoing a cookie-secret rotation restores the old secret but signs everyone out a second time — sessions created after the first rotation stay invalid — so complete the cookie rotation in one pass rather than rolling it back.

## 5. Break-glass admin key

Keep one admin API key available offline for incidents and replace it after every use.

1. Check the current entry and its owner.

   ```sh
   python -c "import json;print([(k['name'],k.get('owner')) for k in json.load(open('deploy/production/secrets/api_keys.json')) if k['role']=='admin'])"
   ```

   Expected: one `breakglass-<date>` entry with an owner set.

2. Issue a new one and capture the token to a mode-600 file.

   ```sh
   set -a; . deploy/production/.env.production; set +a
   umask 077
   python scripts/rotate_secret.py apikey add \
     --file deploy/production/secrets/api_keys.json \
     --name breakglass-$(date +%Y%m%d) --role admin \
     --owner <incident-commander> --not-before-days 0 > deploy/production/secrets/breakglass.txt
   ```

   Expected: `deploy/production/secrets/breakglass.txt` holds the `added ...` line and the token, mode 600. Move the token to the offline store (sealed envelope or vault) and shred the temp file — the token is shown once.

3. Confirm the gateway picked the key up.

   Expected: the hot reload applies within 5 s, so the key works without a restart. Keep it offline until it is needed; do not leave it in a shell history, a ticket, or a chat.

4. On use, record it.

   Expected: the gateway audits the admin request itself. The CLI cannot write the audit log, so also record the operator, the incident ID, and the time in the incident ticket.

5. After every use, retire the key and return to step 2.

   ```sh
   python scripts/rotate_secret.py apikey retire \
     --file deploy/production/secrets/api_keys.json --name breakglass-<date>
   ```

   Expected: `retired breakglass-<date>`; within 5 s the token is rejected.

**Roll back:** a retired break-glass token cannot be restored, because `apikey add` mints a new random token. If a rotation went wrong, issue a fresh `breakglass-<date>` name, store it offline, and retire the broken one — the hot reload needs no restart. If an edit left `api_keys.json` unparseable, the gateway keeps the previous keys and records `config_reload_failed` in the audit log; restore `deploy/production/secrets/api_keys.json.bak` and the reload succeeds within 5 s.

## 6. Ops sidecar and watcher credentials

See `docs/operations.md` for what these are used for.

- **SMTP app password** (alert e-mail). Create a new app password in the Google account, then run
  `python deploy/production/make_secrets.py --ops` (asks again; nothing on the command line) and
  `docker compose ... up -d ops`. Update the watcher with `az functionapp config appsettings set` through a
  mode-600 `@file` (or rerun `deploy/azure/watcher-deploy.sh`). Send `--test-email`, then revoke the old app
  password in the Google account. Rollback: until it is revoked, the old password still works.
- **SAS tokens** (off-box store; valid 1 year). Rerun `deploy/azure/storage-setup.sh`: it issues new tokens,
  writes the VM's into `.env.production` and the watcher's into `secrets/watcher.env`; then `up -d ops` and
  redeploy the watcher settings. Old tokens stay valid until they expire; to revoke them early, rotate the storage
  account key they were signed with (`az storage account keys renew`) and rerun the script.
- **Redis `backup` user** (SYNC/REPLCONF/PING only: a snapshot, no key access). Same dual-password procedure as §3 with
  `ACL SETUSER backup >NEW` / `<OLD` as the `ops` admin user, update `REDIS_BACKUP_PASSWORD` in `.env.production`,
  `python deploy/production/make_secrets.py --upgrade` (rewrites `users.acl`) and `up -d ops`.
- **Viewer API key of the watcher** (live chain checks). Add a new key with `scripts/rotate_secret.py apikey add`,
  set it as `WATCH_API_KEY`, retire the old key.
