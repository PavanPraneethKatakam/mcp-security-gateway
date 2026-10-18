#!/usr/bin/env bash
# Off-box storage for the ops sidecar and the outside watcher (docs/operations.md). Idempotent; prints no secrets.
#
#   RG=mcp-gw-rg LOCATION=northcentralus STORAGE=<globally-unique-name> deploy/azure/storage-setup.sh
#
# Creates one storage account with containers:
#   audit    audit/ + anchors/ — time-based immutability 365 days, UNLOCKED (removable with Azure management
#            rights, never with the VM's credentials)
#   backups  backups/ — deleted after 90 days by a lifecycle rule (long enough for a VM left off for weeks)
#   watcher  the outside watcher's state (only the watcher can write it)
# and writes SAS URLs (valid 1 year) for the VM into deploy/production/.env.production:
#   OPS_AUDIT_STORE_URL, OPS_BACKUP_STORE_URL   create only: no read, list, delete or overwrite
# The watcher's read/list and state SAS URLs go to deploy/production/secrets/watcher.env (mode 600) for
# deploy/azure/watcher-deploy.sh.
#
# Run this on the owner's machine, NOT on the VM: watcher.env holds the watcher's state credential; root on the VM
# must never have it (it could silence the outside alerts). Copy only .env.production to the VM.
set -euo pipefail
: "${RG:?set RG (resource group)}" "${LOCATION:?set LOCATION}" "${STORAGE:?set STORAGE (storage account name)}"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
ENV_FILE="$ROOT/deploy/production/.env.production"
WATCH_ENV="$ROOT/deploy/production/secrets/watcher.env"
[ -f "$ENV_FILE" ] || { echo "run deploy/production/make_secrets.py first" >&2; exit 1; }

az storage account create -g "$RG" -n "$STORAGE" -l "$LOCATION" --sku Standard_LRS --kind StorageV2 \
  --min-tls-version TLS1_2 --allow-blob-public-access false --https-only true -o none
KEY="$(az storage account keys list -g "$RG" -n "$STORAGE" --query '[0].value' -o tsv)"
export AZURE_STORAGE_ACCOUNT="$STORAGE" AZURE_STORAGE_KEY="$KEY"

for c in audit backups watcher; do
  az storage container create -n "$c" --public-access off -o none
done
# Unlocked time-based retention: blobs cannot be modified or deleted for 365 days.
az storage container immutability-policy create -g "$RG" --account-name "$STORAGE" -c audit --period 365 -o none

POLICY="$(mktemp)"
trap 'rm -f "$POLICY"' EXIT
cat > "$POLICY" <<'JSON'
{"rules": [{"enabled": true, "name": "expire-backups", "type": "Lifecycle",
  "definition": {"actions": {"baseBlob": {"delete": {"daysAfterModificationGreaterThan": 90}}},
                 "filters": {"blobTypes": ["blockBlob"], "prefixMatch": ["backups/backups/"]}}}]}
JSON
az storage account management-policy create -g "$RG" --account-name "$STORAGE" --policy "@$POLICY" -o none

EXPIRY="$(python3 -c 'import datetime as d; print((d.datetime.now(d.timezone.utc)+d.timedelta(days=365)).strftime("%Y-%m-%dT%H:%MZ"))')"
BASE="https://$STORAGE.blob.core.windows.net"
sas() { az storage container generate-sas -n "$1" --permissions "$2" --expiry "$EXPIRY" --https-only -o tsv; }

# "c" (create) writes new blobs only; without "w" an existing blob can never be overwritten, whatever the client sends.
OPS_AUDIT_STORE_URL="$BASE/audit?$(sas audit c)" \
OPS_BACKUP_STORE_URL="$BASE/backups?$(sas backups c)" \
python3 - "$ENV_FILE" <<'PY'
import os, sys
from pathlib import Path
p = Path(sys.argv[1])
keys = ("OPS_AUDIT_STORE_URL", "OPS_BACKUP_STORE_URL")
lines = [l for l in p.read_text().splitlines() if l.split("=", 1)[0] not in keys]
lines += [f"{k}='{os.environ[k]}'" for k in keys]
p.write_text("\n".join(lines) + "\n")
os.chmod(p, 0o600)
PY

umask 077
{
  echo "WATCH_AUDIT_READ_URL=$BASE/audit?$(sas audit rl)"
  echo "WATCH_STATE_URL=$BASE/watcher?$(sas watcher rwc)"
  echo "OWNER_BACKUP_READ_URL=$BASE/backups?$(sas backups rl)"
} > "$WATCH_ENV"
chmod 600 "$WATCH_ENV"
echo "storage account $STORAGE ready: containers audit (immutable 365 d), backups (90 d), watcher."
echo "Copy deploy/production/.env.production to the VM; keep secrets/watcher.env OFF the VM."
echo "VM SAS URLs written to $ENV_FILE; watcher/owner SAS URLs to $WATCH_ENV (expire $EXPIRY)."
