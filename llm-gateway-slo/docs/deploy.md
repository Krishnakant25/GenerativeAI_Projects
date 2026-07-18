# Deploying the gateway

Target: **Oracle Cloud Always-Free ARM (Ampere A1) VM**, Docker Compose, per
[ADR-0003](decisions/0003-deployment-target.md). Everything below assumes Ubuntu 22.04 on the VM.

The gateway holds provider API keys and, once public, serves a status page carrying the numbers
this project is judged on. Both facts shape the steps — read the hardening section before
opening port 8000 to the internet.

## 1. Provision

Create an **Ampere A1** instance (Always-Free shape: up to 4 OCPU / 24GB). The x86 Always-Free
shapes are 1GB RAM and will not fit torch plus a 3B model — use ARM.

Oracle **reclaims idle Always-Free instances**. Real gateway traffic (Phase 6 dogfooding) is
usually enough to avoid this, but monitor the host as well as the app: a reclaim looks exactly
like an outage on the status page, and misattributing it would corrupt the very history we're
publishing.

## 2. Install Docker

```bash
sudo apt-get update && sudo apt-get install -y ca-certificates curl git
sudo install -m 0755 -d /etc/apt/keyrings
sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
sudo chmod a+r /etc/apt/keyrings/docker.asc
echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] \
  https://download.docker.com/linux/ubuntu $(. /etc/os-release && echo $VERSION_CODENAME) stable" \
  | sudo tee /etc/apt/sources.list.d/docker.list > /dev/null
sudo apt-get update
sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-compose-plugin
sudo usermod -aG docker $USER   # log out and back in for this to take effect
```

## 3. Configure

```bash
git clone <your-repo-url> && cd llm-gateway-slo
cp .env.example .env
```

Edit `.env`:

- Fill in whichever provider keys you have. Any provider without a key is simply skipped
  (`providers/registry.py`) — the gateway runs on whatever subset you've configured.
- **Set `GATEWAY_ADMIN_TOKEN`.** `/admin/overview` exposes per-key budget state and a live
  traffic tail, and it is **open when this is unset**. That default is deliberate for localhost
  dev and dangerous on a public host. Generate one with `openssl rand -hex 32`.
- Leave `OLLAMA_BASE_URL` alone; compose overrides it to the `ollama` service.

Then replace the dev key in `config/gateway.yaml`. It ships with plaintext `key: dev-key-local`,
which is public knowledge in a public repo. Generate a real key and store only its hash:

```bash
python - <<'EOF'
import hashlib, secrets
k = secrets.token_urlsafe(32)
print("key (give this to the caller, store it nowhere):", k)
print("key_hash (put this in config/gateway.yaml):", hashlib.sha256(k.encode()).hexdigest())
EOF
```

Swap the `key:` line for `key_hash:` — `load_config` accepts either, and the hash form means the
plaintext never sits in the repo or in the container's memory.

## 4. Build and start

```bash
docker compose up -d --build
docker compose exec ollama ollama pull llama3.2:3b   # once; ~2GB into the ollama-models volume
```

The first build takes a while (torch on ARM). **Measured 2026-07-18** by building the real target
platform under QEMU on a dev laptop (`docker buildx build --platform linux/arm64 .`):

| | x86_64 | **linux/arm64 (the deploy target)** |
|---|---|---|
| Image size | 2.2 GB | **478 MB** |
| torch | 2.13.0+cpu | **2.13.0+cpu** |
| CUDA/nvidia wheels | none | **none** |
| Build time | — | ~22 min under emulation (far less native) |

The ARM image is **~4.6x smaller than x86**, not larger as previously assumed here. aarch64 torch
carries none of the MKL/oneDNN bulk the x86 CPU wheel does. The concern that torch might have no
aarch64 wheel and fail to resolve did not materialize — PyPI's ARM CPU wheels resolved cleanly
through the `--extra-index-url` arrangement in the Dockerfile. See ADR-0003.

Emulated builds are slow; on the VM itself this builds natively and much faster.

Verify:

```bash
curl -s localhost:8000/health                 # {"status":"ok"}
curl -s localhost:8000/status | head          # rendered status page
curl -s localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer <your-key>" \
  -H "Content-Type: application/json" \
  -d '{"model":"chat-default","messages":[{"role":"user","content":"ping"}]}'
```

## 5. Expose it

Two layers, and Oracle's is the one people forget:

```bash
# Oracle VCN: add an ingress rule for the port in the subnet's security list (web console).
# Then the instance's own firewall, which blocks by default on Oracle's Ubuntu images:
sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport 443 -j ACCEPT
sudo netfilter-persistent save
```

Prefer putting TLS in front rather than publishing `:8000` directly — the status page is meant to
be linked publicly, and serving it over plain HTTP undercuts the point. Caddy gets you an
automatic certificate:

```bash
sudo apt-get install -y caddy
# /etc/caddy/Caddyfile
#   gateway.example.com {
#       reverse_proxy localhost:8000
#   }
sudo systemctl reload caddy
```

With TLS terminating in Caddy, bind the gateway to loopback by changing the compose port mapping
to `"127.0.0.1:8000:8000"` so the plaintext port is unreachable from outside.

## 6. Operate

`restart: unless-stopped` covers container crashes; enabling Docker at boot covers reboots:

```bash
sudo systemctl enable docker
```

**Back up the `gateway-data` volume.** It holds `traces.db` and `budget.db` — the uptime history
and spend counters. Losing it erases the SLO record, which is the one artifact Phase 6 cannot
reconstruct after the fact:

```bash
docker run --rm -v llm-gateway-slo_gateway-data:/data -v $(pwd):/backup alpine \
  tar czf /backup/gateway-data-$(date +%F).tar.gz -C /data .
```

Routine checks:

```bash
docker compose logs -f gateway     # logs
docker compose ps                  # health status
curl -s localhost:8000/metrics     # Prometheus exposition over the SLO window
df -h                              # traces.db grows with traffic; watch it
```

Redeploy after a config change is a restart, not a rebuild (`config/gateway.yaml` and
`docs/postmortems/` are bind-mounted):

```bash
git pull && docker compose restart gateway   # config / postmortem changes
git pull && docker compose up -d --build     # code changes
```
