# Operations

Operating the gateway while the VM is usually stopped. Everything here is designed for a VM that spends most of its life deallocated and is started for testing and demos.

## 1. Overview

The operations features protect against three failure modes:

- **Losing the audit history with the VM's disk.** The audit store lives on the VM. If the disk is lost, the history is lost with it. The sidecar ships audit rows and chain heads to an Azure Blob storage account outside the VM, and takes verified backups.
- **Someone with root on the VM rewriting the hash-chained audit log.** Root can edit `audit_events.db` and recompute the whole hash chain, so a local check proves nothing against an attacker who owns the machine. Chain heads are therefore anchored off-box, and an outside watcher verifies the off-box copy and the live chain independently.
- **Nobody noticing incidents.** Alert rules run on the VM (audit events, shipping backlog, backups) and in the watcher outside it (power state, health, integrity), and are delivered by e-mail with a started / reminder / resolved lifecycle.

Because the VM is normally stopped, none of this treats a stopped VM as a fault: a deallocated VM never raises `gateway_down`, and stopping it resolves the open incidents.

## 2. What runs where

| Component | Where | What it does |
|---|---|---|
| Ops sidecar (`python -m app.ops.sidecar`) | Container on the VM, started by `deploy/production/docker-compose.ops.yml` | Ships audit rows to the off-box store every 30 s; anchors chain heads every 5 min; runs backups (see §4); evaluates alert rules every 60 s; sends alert e-mail over SMTP. |
| Watcher (`deploy/azure/watcher/`, Azure Function, every 5 min) | Outside the VM, Consumption plan | Reads the VM power state (Reader role on that VM only), calls `/healthz`, verifies the off-box audit copy, and raises `gateway_down`, `audit_integrity` and `vm_left_running`. |
| Storage account | Azure Blob | Container `audit`: prefixes `audit/` and `anchors/`, unlocked time-based immutability of 365 days. Container `backups`: deleted after 90 days by a lifecycle rule. Container `watcher`: the watcher's state. |

The sidecar runs as a separate container with the `gateway-data` volume (audit store) and its own `ops-state` volume; the Redis snapshot comes over the network (shipping cursor, incident book, backup schedule). Nothing in it is on the gateway's request path. `stop_grace_period` is 150 s so the shutdown backup can finish.

## 3. Off-box audit

The shipper reads new rows from `audit_events.db` and writes them to the `audit` container. Object names:

- `audit/<epoch>/EPOCH.json` — a marker written once per epoch (epoch id, sidecar instance, when it was first seen).
- `audit/<epoch>/<table>/<first>-<last>.jsonl` — one object per shipped batch, one JSON row per line; `<first>` and `<last>` are the rowids of the first and last row in that batch; rows are shipped exactly as stored (already redacted), with their `chain_hash`.
- `anchors/<epoch>/<ms>.json` — the chain head of every table (row count, last rowid, chain hash), written every 5 minutes when it changed or is due; the file name is the timestamp in milliseconds.

A cursor in `ops-state/cursor.json` records how far the shipper has got, so a restart continues where it stopped. The cursor is saved only after an upload succeeds; a crash in between re-ships an overlapping batch later, which the verifier accepts only if the overlapping rows are identical. The store refuses overwrites.

**Epochs.** The audit store has a random epoch id, created with the database. `/admin/reset` (the demo reset, which drops the audit tables) starts a new epoch, so the history before and after a reset stays separately verifiable off-box; the reset is itself audited (`admin_reset`) and, in production, alerted (`audit_reset`).

**What the verifier checks.** `python scripts/verify_offbox.py` walks the off-box objects for each epoch and table and checks: shipped rowids are contiguous from 1 (no gaps), overlapping batches agree, the recomputed hash chain matches every row's stored `chain_hash`, every anchor agrees with the chain at its row count, and anchor row counts never decrease. With `--live-url` it also asks the running gateway (`GET /audit/heads`, viewer API key from the file) for its chain hash at the shipped row counts: a VM-side rewrite — even one that recomputes the whole chain — diverges from the off-box copy and is reported. A live epoch that has not been shipped yet (seconds after a reset) is reported as a note, not a problem.

```
python scripts/verify_offbox.py --store URL [--live-url URL --api-key-file FILE]
```

**Honest caveat.** The immutability policy is *unlocked*. Someone with Azure management rights on the subscription — not the VM's credentials — could remove the policy and then alter or delete objects. The design raises that bar, it does not remove it. What the VM's credentials cannot do: the SAS URLs written into `deploy/production/.env.production` grant only *create* on the `audit` and `backups` containers (no read, list, write-over or delete; the client also sends `If-None-Match: *`). Root on the VM can therefore add misleading objects, but cannot change or delete existing ones, and cannot read the off-box copy.

## 4. Backups

**Schedule** (state in `ops-state/sidecar.json`):

- on start, if the last successful backup is older than 24 h;
- every 24 h while running;
- on a clean stop (SIGTERM), if the last successful backup is older than 1 h;
- a failed backup is retried after 15 min.

**Contents:**

- `audit_events.db`, taken with the SQLite online backup API and verified (chain check) before upload;
- a Redis snapshot (RDB), fetched over the network like `redis-cli --rdb` (`SYNC`) as an ACL user `backup` that is allowed only `SYNC`, `REPLCONF` and `PING` — no key reads, and no access to Redis's files (which in Docker belong to the Redis user).

Backups go to the `backups` container. **Secrets are not backed up.** Keep an offline copy of `deploy/production/.env.production` and `deploy/production/secrets/` somewhere outside the VM; without them a restored gateway cannot authenticate or send alerts.

**Retention:** the lifecycle rule deletes backup blobs 90 days after they were written. Backups are only taken while the VM runs, so a VM left off for more than 90 days ends up with none: start it (a backup runs at start-up) before that happens.

## 5. Restore

List what is available:

```
python scripts/restore.py --store URL
```

Restore one backup into an empty directory:

```
python scripts/restore.py --store URL --id ID --to EMPTY_DIR [--offbox AUDIT_URL]
```

The script verifies the object checksums, the hash chains in the restored database, the manifest chain heads, and — with `--offbox` — that the restored rows agree with the off-box copy. It refuses to write into a non-empty directory.

Then put the files in place **with the stack stopped** (`docker compose ... stop gateway ops redis`). Compose
prefixes volume names with the project name (`docker volume ls` shows them, e.g. `mcp-security-gateway_gateway-data`).
Replace `DIR` with the directory the restore wrote to:

```
# Audit store: remove a stale write-ahead log first (it would be replayed onto the restored file) and give the
# files to the gateway user (uid 10001), also on a fresh volume after a disk loss.
docker run --rm -v mcp-security-gateway_gateway-data:/dst -v DIR:/src alpine sh -c \
  'rm -f /dst/audit_events.db-wal /dst/audit_events.db-shm && cp /src/audit_events.db /dst/ && chown -R 10001:10001 /dst'

# Redis runs with appendonly yes, which ignores dump.rdb while an AOF directory exists: replace both.
docker run --rm -v mcp-security-gateway_redis-data:/dst -v DIR:/src alpine sh -c \
  'rm -rf /dst/appendonlydir && cp /src/redis-dump.rdb /dst/dump.rdb && chown 999:1000 /dst/dump.rdb'
```

Start Redis once with the snapshot as its source and switch the AOF back on, then start the rest:

```
docker compose ... run --rm -d --name redis-restore redis \
  redis-server --appendonly no --aclfile /usr/local/etc/redis/users.acl
docker exec redis-restore redis-cli --user ops --pass "$REDIS_ADMIN_PASSWORD" CONFIG SET appendonly yes
docker stop redis-restore            # the AOF now holds the restored data
docker compose ... up -d
```

Check that the local chain verifies: `GET /audit/verify` on the API.

**Restore drill.** Do this into a scratch directory (never over the live volumes) after the initial setup and after every upgrade, so you know the backups are restorable and the restore procedure is still correct.

## 6. Alerts

| Alert key | Raised when | Source |
|---|---|---|
| `auth_failure_burst` | 20 or more `auth_failure` rows in the last 5 minutes (300 s); the detail lists the top three client addresses. | Sidecar |
| `approval_replay` | Any new `approval_replay_attempt` row since the previous evaluation (60 s). | Sidecar |
| `revalidation_failed` | Any new `approval_revalidation_failed` row. | Sidecar |
| `self_approval` | Any new `self_approval_attempt` row. | Sidecar |
| `config_reload_failed` | Any new `config_reload_failed` row. | Sidecar |
| `credential_expiring` | Any new `credential_expiring` row, per key, at most once a day per key. | Sidecar |
| `audit_integrity` | The local hash chain does not verify (`/audit/verify` reports a bad table); or, in the watcher, the off-box verification fails while the VM is running. | Sidecar, watcher |
| `audit_reset` | Any new `admin_reset` row, only where `OPS_PRODUCTION` is true. | Sidecar |
| `shipping_backlog` | Audit rows unshipped for more than 15 minutes (off-box store unreachable?). | Sidecar |
| `backup_failed` | The last backup job failed; or the sidecar has been running for 1 h with no successful backup in the last 24 h. | Sidecar |
| `gateway_down` | The VM has been running for at least 10 minutes and two consecutive `/healthz` checks failed. | Watcher |
| `vm_left_running` | The VM has been running for more than 12 h; reminded every 12 h (cost reminder, not a fault). | Watcher |

**E-mail behaviour.** Each incident sends one `started` e-mail, one `resolved` e-mail after 10 quiet minutes, and a `reminder` after 24 h if it is still active (`vm_left_running` reminds every 12 h instead). If an incident clears before the started e-mail went out, no e-mail is sent for it. Subjects are `[mcp-gateway] <key> started`, `[mcp-gateway] <key> resolved` or `[mcp-gateway] <key> reminder`.

Stopping the VM never alerts: a VM that is not running is not an outage. Stopping it resolves `gateway_down`, and also `audit_integrity` and `vm_left_running`, immediately.

E-mail bodies contain only kinds, principals, approval and event ids, counts and client addresses. They never contain tokens or tool parameters.

If e-mail is not configured (no alert address, SMTP user or password file), alerts are written to the sidecar log instead; `--test-email` reports the missing settings.

## 7. Setup

1. Create the secrets:

   ```
   python deploy/production/make_secrets.py --ops
   ```

   It asks for the alert address, the SMTP account and the Gmail app password. It rewrites `users.acl` with the new Redis `backup` user: restart Redis afterwards (`docker compose ... restart redis`), otherwise backups fail with an authentication error and `backup_failed` is e-mailed. The Google account needs 2-step verification, and the app password is stored only in `deploy/production/secrets/ops_smtp_password` (a Docker secret; mode 644 because Docker bind-mounts the file and the container user must read it — the directory is git-ignored and the VM has one user). This also creates the Redis `backup` ACL user.

2. Create the storage account and the SAS URLs:

   ```
   RG=... LOCATION=... STORAGE=... deploy/azure/storage-setup.sh
   ```

   Run it on your own machine, **not on the VM**. Idempotent. It writes `OPS_AUDIT_STORE_URL` and `OPS_BACKUP_STORE_URL` into `deploy/production/.env.production` (copy that file to the VM), and the watcher's read and state SAS URLs into `deploy/production/secrets/watcher.env` (mode 600), which must never reach the VM: with it, root on the VM could rewrite the watcher's state and silence the outside alerts.

3. Start the stack with the ops overlay:

   ```
   docker compose -f docker-compose.yml -f deploy/production/docker-compose.prod.yml \
       -f deploy/production/docker-compose.ops.yml \
       --env-file deploy/production/.env.production up -d
   ```

4. Check that e-mail works:

   ```
   docker compose ... exec ops python -m app.ops.sidecar --test-email
   ```

5. Deploy the watcher:

   ```
   RG=... LOCATION=... VM=... FUNCAPP=... FNSTORAGE=... \
   HEALTH_URL=https://api.<ip>.sslip.io/healthz API_URL=https://api.<ip>.sslip.io \
   deploy/azure/watcher-deploy.sh
   ```

   It asks for the SMTP app password and, optionally, a viewer API key for live chain checks. The Function gets the Reader role on that VM only.

6. Run the first restore drill (§5) into a scratch directory.

**Local run without Azure.** Point the sidecar at a local directory instead of a storage account:

```
OPS_STORE_DIR=file:///path
```

## 8. Costs and limits

- Storage: a few small objects per day; the bill is cents per month. Backups are deleted after 90 days, which bounds growth.
- Azure Function: the watcher runs every 5 minutes, about 8,600 runs per month, which fits inside the free Consumption grant. The Function's own storage account is the only other cost.
- SAS tokens expire after 1 year. When they do, shipping and the watcher stop; rerun `deploy/azure/storage-setup.sh` to reissue them (see `docs/operations-rotation.md`).
- If the student subscription is disabled, the watcher stops running and there are no outside alerts; off-box shipping also stops. The gateway itself keeps working while the VM is running.
- Gmail sending limits (hundreds of messages a day) are far above the alert volume: each incident sends at most a started, a resolved and a daily reminder e-mail.