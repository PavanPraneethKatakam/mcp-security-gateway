# Public deployment on one Azure VM (Azure for Students)

Same production-style stack as `deploy/production` (Caddy TLS proxy with console login, gateway in production
mode, password-protected Redis), on a public VM with Let's Encrypt certificates.

| Item | Value used |
|---|---|
| Subscription | Azure for Students (allowed regions: mexicocentral, belgiumcentral, denmarkeast, northcentralus, norwayeast) |
| Region / size | northcentralus / Standard_B2als_v2 (2 vCPU, 4 GB; Standard_B2s had no capacity) + 2 GB swap |
| OS | Ubuntu 24.04, Docker 29 + Compose 2.40 from Ubuntu packages |
| Firewall | SSH only from the owner's IP; 80/443 from the Internet (80 = ACME challenge + redirect) |
| Hostnames | `console.<ip>.sslip.io`, `api.<ip>.sslip.io` (sslip.io resolves to the embedded IP) |

```bash
# on the VM, in the repository copy. Model weights are copied separately and must be readable by the container
# user (uid 10001): chmod 644 app/models/prompt_classifier/model.safetensors
python3 deploy/production/make_secrets.py            # an existing deployment instead: make_secrets.py --upgrade (once)
IP=$(curl -s https://api.ipify.org)
docker compose -f docker-compose.yml -f deploy/production/docker-compose.prod.yml -f deploy/azure/docker-compose.azure.yml \
    --env-file deploy/production/.env.production up -d --build   # with CONSOLE_SITE and API_SITE exported
```

Cost control (approximate list prices; check Cost Management in the portal):

| Part | Running | Deallocated |
|---|---|---|
| VM compute, Standard_B2als_v2 | ~$27/month | $0 |
| OS disk, 64 GB Premium SSD (Standard SSD ~$5 if switched while deallocated) | ~$10/month | ~$10/month |
| Static public IP | ~$3.60/month | ~$3.60/month |

`az vm deallocate -g mcp-gw-rg -n mcp-gateway-vm` stops compute billing; `az vm start -g mcp-gw-rg -n mcp-gateway-vm`
resumes with the same IP, URLs and certificate. Every service has `restart: unless-stopped`, so the stack comes back by
itself: measured deallocate 32 s, start 41 s, site answering 57 s after the start command, 34/34 checks passed afterwards.
Remove everything: `az group delete -n mcp-gw-rg`.

## Deployed instance (2026-09-26)

- Console: https://console.52.162.234.78.sslip.io/ui/ (login: user `operator`, password in the owner's credentials file)
- API: https://api.52.162.234.78.sslip.io (bearer keys; `GET /healthz` is public)
- Certificate: Let's Encrypt (issuer YE1), valid to 2026-12-25, renewed automatically by Caddy
- Check: `reports/azure_deployment_check.md` — 34/34 passed over the public internet with certificate verification
  (run on the VM: `VERIFY_CONSOLE_URL=... VERIFY_API_URL=... VERIFY_COMPOSE_EXTRA=deploy/azure/docker-compose.azure.yml
  VERIFY_REPORT=azure_deployment_check python3 deploy/production/verify.py`)
- Problems found only on a real Linux host, both fixed: the key-digest secret and the model weights were mode 600, which
  the container user cannot read through a bind mount (macOS/Colima file sharing had hidden it).

## Operations (off-box audit, backups, e-mail alerts)

Optional: `python3 deploy/production/make_secrets.py --ops`, `deploy/azure/storage-setup.sh`, add
`-f deploy/production/docker-compose.ops.yml` to the compose command above, and deploy the outside watcher with
`deploy/azure/watcher-deploy.sh`. The watcher knows the VM is usually deallocated: stopping it never sends an alert.
Details: `docs/operations.md`.
