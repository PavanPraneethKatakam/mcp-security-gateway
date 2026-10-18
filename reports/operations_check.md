# Operations (sub-project E) — evidence

Branch `feature/operations`. What was built: `docs/operations.md`.

## Tests

| | Result |
|---|---|
| Before E (master after D) | 774 passed, 3 xfailed |
| After E | **865 passed, 3 xfailed** (+91: audit epochs/heads, object stores, shipper, off-box verifier incl. a fully recomputed chain, backup/restore incl. Redis and concurrent writes, alert rules and incidents, mailer, sidecar scheduling, outside watcher, `make_secrets --ops`) |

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
