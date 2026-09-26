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
# on the VM, in the repository copy (model weights copied separately: app/models/prompt_classifier/model.safetensors)
python3 deploy/production/make_secrets.py
IP=$(curl -s https://api.ipify.org)
docker compose -f docker-compose.yml -f deploy/production/docker-compose.prod.yml -f deploy/azure/docker-compose.azure.yml \
    --env-file deploy/production/.env.production up -d --build   # with CONSOLE_SITE, API_SITE, CADDY_TLS exported
```

Cost control: `az vm deallocate -g mcp-gw-rg -n mcp-gateway-vm` stops compute billing (disk and public IP still
cost a little); `az vm start -g mcp-gw-rg -n mcp-gateway-vm` resumes (the public IP is static).
Remove everything: `az group delete -n mcp-gw-rg`.
