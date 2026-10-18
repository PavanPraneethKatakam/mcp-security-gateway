#!/usr/bin/env bash
# Deploy the outside watcher (Azure Function, Consumption plan) — docs/operations.md.
#
#   RG=mcp-gw-rg LOCATION=northcentralus VM=mcp-gateway-vm FUNCAPP=<unique-name> FNSTORAGE=<unique-name> \
#   HEALTH_URL=https://api.<ip>.sslip.io/healthz API_URL=https://api.<ip>.sslip.io \
#   deploy/azure/watcher-deploy.sh
#
# Needs deploy/production/secrets/watcher.env (from storage-setup.sh) and .env.production (OPS_ALERT_TO,
# OPS_SMTP_USER from make_secrets.py --ops). Asks for the SMTP app password and, optionally, a viewer API key
# (input hidden); app settings are passed through a temporary mode-600 file, never on the command line.
set -euo pipefail
: "${RG:?}" "${LOCATION:?}" "${VM:?}" "${FUNCAPP:?}" "${FNSTORAGE:?}" "${HEALTH_URL:?}"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
SECRETS="$ROOT/deploy/production/secrets"
[ -f "$SECRETS/watcher.env" ] || { echo "run deploy/azure/storage-setup.sh first" >&2; exit 1; }

VM_ID="$(az vm show -g "$RG" -n "$VM" --query id -o tsv)"
az storage account create -g "$RG" -n "$FNSTORAGE" -l "$LOCATION" --sku Standard_LRS --min-tls-version TLS1_2 \
  --allow-blob-public-access false -o none
az functionapp create -g "$RG" -n "$FUNCAPP" --storage-account "$FNSTORAGE" --consumption-plan-location "$LOCATION" \
  --runtime python --runtime-version 3.11 --functions-version 4 --os-type Linux --assign-identity '[system]' -o none
PRINCIPAL="$(az functionapp identity show -g "$RG" -n "$FUNCAPP" --query principalId -o tsv)"
az role assignment create --assignee-object-id "$PRINCIPAL" --assignee-principal-type ServicePrincipal \
  --role Reader --scope "$VM_ID" -o none

read -rsp 'SMTP app password: ' SMTP_PASSWORD; echo
read -rsp 'Viewer API key for live chain checks (empty to skip): ' API_KEY; echo
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
chmod 700 "$WORK"
VM_ID="$VM_ID" SMTP_PASSWORD="$SMTP_PASSWORD" API_KEY="$API_KEY" python3 - "$ROOT" "$WORK/settings.json" <<'PY'
import json, os, sys
from pathlib import Path
root, out = Path(sys.argv[1]), Path(sys.argv[2])
def env_file(p):
    d = {}
    for line in p.read_text().splitlines():
        k, sep, v = line.partition("=")
        if sep:
            d[k.strip()] = v.strip().strip("'\"")
    return d
prod, watch = env_file(root / "deploy/production/.env.production"), env_file(root / "deploy/production/secrets/watcher.env")
settings = {
    "WATCH_VM_ID": os.environ["VM_ID"], "WATCH_HEALTH_URL": os.environ["HEALTH_URL"],
    "WATCH_API_URL": os.environ.get("API_URL", ""), "WATCH_API_KEY": os.environ["API_KEY"],
    "WATCH_AUDIT_READ_URL": watch["WATCH_AUDIT_READ_URL"], "WATCH_STATE_URL": watch["WATCH_STATE_URL"],
    "WATCH_SMTP_HOST": prod.get("OPS_SMTP_HOST", "smtp.gmail.com"), "WATCH_SMTP_PORT": prod.get("OPS_SMTP_PORT", "587"),
    "WATCH_SMTP_USER": prod["OPS_SMTP_USER"], "WATCH_SMTP_PASSWORD": os.environ["SMTP_PASSWORD"],
    "WATCH_ALERT_TO": prod["OPS_ALERT_TO"], "WATCH_CONSOLE_URL": prod.get("OPS_CONSOLE_URL", ""),
}
out.write_text(json.dumps([{"name": k, "value": v, "slotSetting": False} for k, v in settings.items()]))
os.chmod(out, 0o600)
PY
unset SMTP_PASSWORD API_KEY
az functionapp config appsettings set -g "$RG" -n "$FUNCAPP" --settings "@$WORK/settings.json" -o none

PKG="$WORK/pkg"
mkdir -p "$PKG/app/gateway" "$PKG/app/mcp" "$PKG/app/ops"
cp "$ROOT"/deploy/azure/watcher/{function_app.py,host.json,requirements.txt} "$PKG/"
cp "$ROOT/app/__init__.py" "$PKG/app/"
cp "$ROOT/app/gateway/__init__.py" "$ROOT/app/gateway/store.py" "$PKG/app/gateway/"
cp "$ROOT/app/mcp/__init__.py" "$ROOT/app/mcp/schemas.py" "$PKG/app/mcp/"
cp "$ROOT"/app/ops/{__init__,objectstore,verify,alerts,mailer,watcher}.py "$PKG/app/ops/"
(cd "$PKG" && zip -qr "$WORK/watcher.zip" .)
az functionapp deployment source config-zip -g "$RG" -n "$FUNCAPP" --src "$WORK/watcher.zip" --build-remote true -o none
echo "watcher deployed to $FUNCAPP (Reader on $VM only); it runs every 5 minutes."
