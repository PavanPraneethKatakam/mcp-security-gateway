# Operations (sub-project E) — evidence

Branch `feature/operations`. What was built: `docs/operations.md`.

## Tests

| | Result |
|---|---|
| Before E (master after D) | 774 passed, 3 xfailed |
| After E | **883 passed, 3 xfailed** (+109: audit epochs/heads, object stores, shipper, off-box verifier incl. a fully recomputed chain, backup/restore incl. Redis and concurrent writes, alert rules and incidents, mailer, sidecar scheduling, outside watcher, `make_secrets --ops`) |

## Local end-to-end run (no Azure, no Docker)

A real gateway (`uvicorn app.main:app`, development mode, temporary data directory) and the ops sidecar
(`OPS_STORE_DIR=file://…`, production rules on, short intervals) with a recording mailer in place of SMTP
(SMTP itself is covered by unit tests with a fake server):

- 5 tool calls, then 22 requests with an invalid key, then `/admin/reset`, then 1 tool call.
- E-mails, in order: `auth_failure_burst started`, `audit_reset started`, `auth_failure_burst resolved`,
  `audit_reset resolved` — one started and one resolved per incident.
- Off-box verification with the live gateway's heads: **OK**, both epochs present (before the reset: 5 events,
  21 audit rows; after: 1 event, 1 audit row), no problems.
- Backups: one at start-up, one on the clean stop (> 1 h since the last); restore of the start-up backup into an
  empty directory verified its chains, its manifest heads and the off-box copy: **OK**.

Checked separately against a local `redis-server` 8: the Redis `backup` ACL user can run BGSAVE, INFO and PING and is
refused GET, SET, FLUSHALL and CONFIG.

## Regression: evaluation decisions unchanged

`scripts/evaluate.py --skip-injection --skip-anomaly` on this branch compared with `reports/evaluation.json` on
`master`: `gateway.{rules,ml}.{decisions, per_category, prevention, n_traces}` are **identical** (1,000 traces each).
E adds nothing to the request path.

## Final review

A fresh reviewer read the whole branch ("not ready: with fixes"). Fixed, each with a test that failed first: the
outside watcher's live check failing (exactly when the gateway is down) no longer hides `gateway_down`, and its state is
saved even on errors; the `ops-state` directory exists and belongs to the container user; no job error (Redis, SQLite,
I/O) can stop the sidecar; chain heads, the epoch check and row reads each use one SQLite snapshot, so a concurrent
append or reset can never plant a false anchor or misfile rows in the immutable store; VM-side alert rules follow a
saved audit-row cursor (rows written while the gateway starts or while the sidecar restarts are no longer missed); the
watcher reports a change of the live epoch from outside; an alert whose e-mail could not be sent is kept until it is
delivered; closed epochs are verified once; no SAS URL appears in settings errors or watcher errors. Script and doc
fixes: create-only SAS (no overwrite permission), 90-day backup retention, a safe restore procedure, storage setup
run off the VM, and restarting Redis after `make_secrets.py --ops`. The local end-to-end run was repeated after the
fixes with the same result.

## Docker run (Colima, local) — 2026-10-18

The full production stack with the OIDC and ops overlays: gateway, Redis (ACL users), Caddy, oauth2-proxy, Keycloak
and the ops sidecar. Found two problems that only show in containers, both fixed on `fix/ops-live-findings` with tests:

- **Redis backup failed with PermissionError:** Redis writes `dump.rdb` mode 0600 as its own user (uid 999); the
  sidecar runs as uid 10001. The snapshot is now fetched over the network (`SYNC`, like `redis-cli --rdb`); the
  `backup` ACL user is limited to `SYNC`, `REPLCONF`, `PING` and still cannot read keys (tested against redis-server
  with the production ACL template). The sidecar no longer mounts Redis's volume.
- **The sidecar inherited the image's HTTP health check** and would have been reported unhealthy; it is disabled for
  the ops service.

After the fixes, in the containers: the sidecar shipped the audit store and wrote anchors; it raised the incidents the
earlier checks had really caused (an approval replay from `verify.py`, alice's self-approval attempt, the admin reset)
and, with SMTP pointed at a closed port, logged "alert e-mail failed; will retry" (real Gmail delivery still needs the
owner's app password). A backup (audit store + Redis snapshot over the network), a restore drill checked against the
off-box copy, and off-box verification against the live gateway (`--live-url http://gateway:8000`) all returned OK.

## Azure deployment — configured, not run

The VM is deallocated and the Gmail app password is the owner's, so the storage account, the outside watcher and
real e-mail delivery have not been run. `storage-setup.sh` and `watcher-deploy.sh` are syntax-checked and every
`az` flag they use was checked against the installed Azure CLI. To run it (on the VM unless noted):

1. `python3 deploy/production/make_secrets.py --upgrade` (existing deployment, once) and `--ops`.
2. On a machine with the Azure CLI: `RG=mcp-gw-rg LOCATION=northcentralus STORAGE=<name> deploy/azure/storage-setup.sh`
   (writes the SAS URLs into `.env.production`; copy it to the VM).
3. Start the stack with `-f deploy/production/docker-compose.ops.yml`; `docker compose … exec ops python -m
   app.ops.sidecar --test-email` → the test e-mail arrives.
4. `deploy/azure/watcher-deploy.sh` (see `docs/operations.md` §7).
5. `docker compose … stop gateway` with the VM running → `gateway_down started` within ~15 min; start it →
   `resolved`. `az vm deallocate` → no e-mail (an open incident is resolved).
6. Restore drill: `python scripts/restore.py --store <read URL> --id <id> --to /tmp/drill --offbox <audit read URL>`.
