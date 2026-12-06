# Deployment (Phase 8)

The system runs on one Linux server, behind HTTPS, deployed automatically from GitHub
by Git SHA, with a checked rollout and automatic rollback.

```mermaid
flowchart LR
    I((Internet)) -->|443 HTTPS| C[Caddy<br/>TLS + basic auth]
    subgraph VM [Ubuntu VM: ufw allows only 22, 80, 443]
        C -->|/v1, /health, /docs| A[api]
        C -->|/ + password| D[dashboard]
        D --> A
        A --> P[(db)]
        A --> M[mlflow<br/>127.0.0.1 only]
    end
    G[GitHub Actions] -->|SSH as deploy:<br/>bash deploy.sh SHA| VM
    R[(GHCR images<br/>by Git SHA)] -->|docker pull| VM
    L[Your laptop] -.->|SSH tunnel: publish model| M
```

> **Honest scope.** This is a single small server. It has HTTPS, a firewall, no exposed
> databases, checked deploys and rollback. It does **not** have redundancy (one machine,
> one API container), zero-downtime deploys, backups, or monitoring yet (Phase 9). See
> [Known limitations](#9-known-limitations).

---

## 1. What is where

| File (in [`deploy/`](../deploy/)) | Where it runs | Purpose |
|---|---|---|
| [`bootstrap.sh`](../deploy/bootstrap.sh) | Server, once, as root | 8.1: updates, Docker, `deploy` user, SSH hardening, firewall, fail2ban, swap |
| [`docker-compose.prod.yml`](../deploy/docker-compose.prod.yml) | Server | 8.2: the production stack (pulls images, never builds) |
| [`Caddyfile`](../deploy/Caddyfile) | Server | 8.2: HTTPS, routing, dashboard password, security headers |
| [`.env.prod.example`](../deploy/.env.prod.example) | Template → server's `.env` | Secrets. The real file exists **only** on the server |
| [`deploy.sh`](../deploy/deploy.sh) | Server | 8.3: deploy a SHA, verify, roll back automatically |
| [`deploy.yml`](../.github/workflows/deploy.yml) | GitHub Actions | 8.3: runs `deploy.sh` over SSH after CD; manual rollback |

Server folder: `/srv/fraud-detection/` holds `docker-compose.prod.yml`, `Caddyfile`,
`deploy.sh` (copied by CD on every deploy), `.env` (yours, `chmod 600`), and the state
files `.deployed_sha` / `.previous_sha`.

---

## 2. Step 8.1: get a server

**Requirements:** Ubuntu 22.04 or 24.04, **4 GB RAM or more** (measured: API ~565 MB,
MLflow ~380 MB, Postgres, dashboard, Caddy; plus headroom), 20 GB disk, a public IPv4
address. Images are built for both **amd64** and **arm64**. Verified for arm64: all 114
pinned packages have arm64 wheels, and the API image built under emulation (24 min,
693 MB) imports LightGBM, XGBoost, SHAP, MLflow and the API code on `aarch64`.

**Free option the guide suggests: Oracle Cloud Always Free.** Create an *Ampere A1*
instance (arm64; up to 4 cores / 24 GB RAM free) with the Ubuntu image. The free *AMD
micro* shape has only 1 GB RAM: too small for this stack. Oracle asks for a card to
verify identity; Always Free resources are not charged, but check the current terms
yourself. Any other provider with a 4 GB Ubuntu VM works the same way.

### 2.1 SSH key (on your laptop, PowerShell)

```powershell
ssh-keygen -t ed25519 -C "fraud-detection server" -f $HOME\.ssh\fraud_server
# Paste the contents of $HOME\.ssh\fraud_server.pub into the provider's "SSH keys" field
# when you create the VM. Never share the file WITHOUT .pub (that is the private key).
```

### 2.2 Open the ports in the provider's firewall

Cloud providers have their *own* firewall in front of the VM. Allow inbound **TCP 22, 80,
443** (and UDP 443 for HTTP/3):

- Oracle: Networking → Virtual Cloud Networks → your VCN → Security Lists → Default →
  *Add Ingress Rules* (source `0.0.0.0/0`, TCP, destination ports `80` and `443`).
- **Oracle Ubuntu images also ship their own `iptables` rules** that reject everything but
  SSH. If 80/443 still time out after bootstrap, list them with
  `sudo iptables -L INPUT --line-numbers` and remove the final `REJECT` line
  (`sudo iptables -D INPUT <number>`), then `sudo netfilter-persistent save`.

### 2.3 Prepare the server (once)

```powershell
scp -i $HOME\.ssh\fraud_server deploy\bootstrap.sh ubuntu@SERVER_IP:
ssh -i $HOME\.ssh\fraud_server ubuntu@SERVER_IP "sudo bash bootstrap.sh"
ssh -i $HOME\.ssh\fraud_server deploy@SERVER_IP "docker version"   # must work as 'deploy'
```

**Keep your current SSH session open until the new login works.** The script disables
password login, so a missing key would lock you out. It copies the keys of the account
you ran it from (`ubuntu`) to `deploy`. On Oracle, the default user is `ubuntu`; on some
providers it is `root` or `admin`.

**Tested** in a fresh Ubuntu 24.04 system (a systemd container standing in for a VM):
94 s, exit 0. Checked afterwards: `deploy` is in the `docker` group and has no sudo,
`sshd -T` shows `passwordauthentication no` and `permitrootlogin no`, ufw allows only
22/80/443, fail2ban guards SSH, and automatic security updates are active. A second run
exits 0 and changes nothing.

### 2.4 A domain name (free)

HTTPS certificates need a name, not an IP address. [DuckDNS](https://www.duckdns.org)
gives a free subdomain: sign in, create e.g. `my-fraud-demo`, and set its IP to the
server's public IP. Check with `nslookup my-fraud-demo.duckdns.org`.

---

## 3. Step 8.2: first start

Copy the deploy files from your laptop (CD does this automatically later):

```powershell
scp -i $HOME\.ssh\fraud_server deploy\docker-compose.prod.yml deploy\Caddyfile deploy\deploy.sh deploy\.env.prod.example deploy@SERVER_IP:/srv/fraud-detection/
```

Then on the server, as `deploy`:

```bash
cd /srv/fraud-detection
cp .env.prod.example .env && chmod 600 .env && nano .env   # fill in every value
docker run --rm caddy:2.11 caddy hash-password --plaintext 'choose-a-password'
#   -> paste the output into DASHBOARD_PASSWORD_HASH, inside SINGLE quotes
```

Pick the version: the full Git SHA of the latest green commit on `main` (Actions → CD →
the run's summary shows `docker pull ...:<sha>`). If the GHCR packages are private,
first `docker login ghcr.io -u <you>` with a token that has only `read:packages`.

**The model registry starts empty**, so the API would never become ready. First run only:

```bash
# on the server
IMAGE_TAG=<sha> docker compose -f docker-compose.prod.yml up -d --wait db mlflow
```

```powershell
# on your laptop: an SSH tunnel makes the server's MLflow appear at 127.0.0.1:5001
ssh -i $HOME\.ssh\fraud_server -N -L 5001:127.0.0.1:5000 deploy@SERVER_IP
# in a second terminal (project folder, venv active):
python -m fraud.training.publish --target http://127.0.0.1:5001 --check
```

```bash
# on the server
bash deploy.sh <sha>
```

Open `https://my-fraud-demo.duckdns.org` (dashboard, asks for the password) and
`https://my-fraud-demo.duckdns.org/docs` (API). Caddy requested the certificate from
Let's Encrypt on its first start. If that failed, `docker compose -f
docker-compose.prod.yml logs caddy` says why (usually: DNS not pointing at the server yet,
or port 80 blocked).

**Card history.** The production database starts with no card history, so every card is
"new" at first (the cold-start case from Phase 5). That is realistic for a fresh system.
Loading the 1.85M historical rows is possible through an SSH tunnel to Postgres, but it is
optional and not part of this phase.

---

## 4. Step 8.3: how a deploy works

`bash deploy.sh <sha>`:

1. **Pull** the three images for that SHA. If the pull fails, **nothing changes**.
2. **Switch**: `docker compose up -d --wait` replaces the containers and waits until each
   passes its health check (liveness).
3. **Verify through Caddy over HTTPS**: `/health/ready` must report model loaded and
   database reachable within 120 s, and one real `POST /v1/predict` (with an API key)
   must return 200.
4. **Success:** record the SHA (`.deployed_sha`), remember the one before
   (`.previous_sha`).
5. **Failure:** print container status and API logs, **start the previous SHA again**,
   verify it, and exit 1 (so the GitHub job turns red).

```bash
bash deploy.sh status      # what runs, what a rollback would restore
bash deploy.sh rollback    # go back one version (run it again to go forward)
```

A lock file stops two deploys running at once. Each verification writes one prediction
with merchant `deploy-smoke-test` to the production database. It is visible in the
dashboard's numbers and can be filtered out by that merchant name.

### Rehearsal (2026-12-06, on the laptop, real `docker-compose.prod.yml` + Caddy + `deploy.sh`)

Caddy served `localhost` with its own local certificate on ports 8080/8443. Fake "SHAs"
were local image tags; `ccccccc` was a deliberately broken API that stays *alive* but
never becomes *ready* (it asks for a model alias that does not exist).

| Scenario | Result |
|---|---|
| First deploy `aaaaaaa` (after publishing the model through the loopback port) | ✅ 31 s to verified |
| Update to `bbbbbbb` | ✅ verified; rollback target = `aaaaaaa` |
| Bad `ccccccc` | ✅ readiness failed → **automatic rollback** to `bbbbbbb`, verified in 43 s; exit 1 |
| `deploy.sh rollback` | ✅ back to `aaaaaaa` in 45 s |
| SHA with no images (`ddddddd`, real pull) | ✅ "pull failed; nothing changed", old version kept serving |

Security probes against the rehearsal stack (all as expected):

| Request | Status |
|---|---|
| Dashboard without / with wrong / with right password | 401 / 401 / 200 |
| Dashboard live-update websocket through Caddy | 101 (works) |
| `/health/ready`, `/docs` (public) | 200 |
| `/v1/predict`, `/v1/predictions` without API key | 401 |
| Plain HTTP | 308 redirect to HTTPS |
| Direct ports 8000 (API), 8501 (dashboard), 5432 (Postgres) | closed |
| Headers | HSTS, `nosniff`, `no-referrer`; server banner removed |

The rehearsal also found a bug (the diagnostic `ps` after a failed deploy lacked
`IMAGE_TAG`); fixed and re-tested.

**Not rehearsed:** a real VM, real DNS and a real Let's Encrypt certificate, and the
`deploy.yml` SSH job. These need your server and are verified on the first real deploy.

---

## 5. Automatic deploys from GitHub

After CD pushes the images, [`deploy.yml`](../.github/workflows/deploy.yml) copies the
deploy files to the server and runs `deploy.sh <sha>` over SSH, then checks
`https://<domain>/health/ready` **from the internet**. It is skipped until configured.

**A separate key for GitHub** (do not reuse your personal key):

```powershell
ssh-keygen -t ed25519 -C "github-actions deploy" -f $HOME\.ssh\fraud_ci
# Press Enter twice: NO passphrase (GitHub cannot type one). Its protection is that it
# lives only in GitHub's encrypted secrets and only opens the deploy account.

# Add its public half to the server. tr removes the Windows line ending PowerShell adds
# (with it, sshd silently ignores the key).
Get-Content $HOME\.ssh\fraud_ci.pub | ssh -i $HOME\.ssh\fraud_server deploy@SERVER_IP "tr -d '\r' >> ~/.ssh/authorized_keys"

ssh-keyscan -t ed25519 SERVER_IP          # the server's identity, for DEPLOY_KNOWN_HOSTS
```

GitHub → Settings → Environments → **New environment** `production`, then add:

| Kind | Name | Value |
|---|---|---|
| Secret | `DEPLOY_SSH_KEY` | contents of `fraud_ci` (the file **without** `.pub`) |
| Variable | `DEPLOY_HOST` | server IP or DuckDNS name |
| Variable | `DEPLOY_DOMAIN` | the DuckDNS name (used for the HTTPS check) |
| Variable | `DEPLOY_USER` | `deploy` (optional, that is the default) |
| Variable | `DEPLOY_KNOWN_HOSTS` | the `ssh-keyscan` output line |

Optional but recommended: in the same environment, **Required reviewers** = you. Every
production deploy then waits for your click.

**Why the host key is pinned:** without `DEPLOY_KNOWN_HOSTS`, the job could not tell the
real server from an impostor, and would hand it the GHCR token. Pipelines should never
use `StrictHostKeyChecking=no`.

**Registry login:** the job logs the server in to GHCR with *that run's* short-lived
token (sent over SSH stdin) and logs out afterwards, so no long-lived token is stored on
the server. Private packages therefore work for automatic deploys. For manual deploys,
either make the packages public (the repository is public anyway, and the images contain
no secrets) or log in yourself with a `read:packages` token.

**Rollback from GitHub:** Actions → Deploy → *Run workflow* → enter an older SHA. Its
images are still in GHCR, so nothing is rebuilt.

---

## 6. Rollback and database migrations (read before adding a migration)

`deploy.sh rollback` restores **code**, not the database. The API runs
`alembic upgrade head` on start. If version B added a migration and you roll back to A,
A's code does not know B's revision, so Alembic refuses to start and **the rollback
fails**.

The rule that keeps rollback safe: **expand, then contract.**

1. Release 1 *adds* (new column nullable / new table). The old code ignores it, so
   rollback is safe.
2. Release 2 starts using it.
3. Release 3, once nothing old can come back, removes what is unused.

If a destructive migration is unavoidable: before rolling back, run the downgrade with
the **new** image (`docker compose ... run --rm api alembic downgrade <A's revision>`),
then deploy A. Take a database backup first.

---

## 7. Everyday operations

```bash
cd /srv/fraud-detection
bash deploy.sh status
docker compose -f docker-compose.prod.yml logs -f --tail 50 api    # JSON logs
docker compose -f docker-compose.prod.yml logs caddy | tail        # TLS / access log
docker system df                                                     # disk use
docker image prune -a --filter "until=720h"                          # drop images > 30 days
```

---

## 8. Secrets: where each one lives

| Secret | Lives in | Never in |
|---|---|---|
| Postgres password, API keys, card-hash salt, dashboard password hash | Server `.env` (`chmod 600`) | Git, images, GitHub |
| SSH key for deploys (`fraud_ci`) | GitHub environment secret + server `authorized_keys` (public half) | Git, the server (private half) |
| GHCR pull token | Nowhere permanent (per-run token) | Server disk |
| Your personal SSH key (`fraud_server`) | Your laptop | Anywhere else |

---

## 9. Known limitations

| Limitation | Effect | What would fix it |
|---|---|---|
| One API container, replaced in place | A bad version serves errors until rollback (rehearsal: ~2.5 min from switch to rolled back); even a good deploy has a short gap | Blue/green or rolling deploy behind Caddy |
| No database backups yet | Losing the VM's disk loses predictions and labels | Nightly `pg_dump` to object storage, restore drill (runbook) |
| Rollback is code-only | Destructive migrations break rollback | Expand/contract migrations (section 6) |
| No metrics or alerts | Problems are found by people, not alarms | Phase 9: Prometheus + Grafana, alerts |
| Single small VM | No high availability; CPU-bound latency (p95 125 ms in the container) | More replicas / bigger machine; vectorised features |
| Dashboard protected by basic auth only | One shared password, no per-user audit | Real login (OIDC) in front of the dashboard |
| `/docs` and `/health` are public | Reveals the API's shape and model version (no data) | Restrict by IP or auth if required |
| No rate limiting | A client with a key can flood the API | Rate limiting at the proxy |
| Deploy check writes a real prediction row | Small noise in production numbers | A dedicated, filtered smoke-test card |
| arm64 images are built under emulation | Slow CD (first API build ~24 min on the laptop) | GitHub's native arm64 runners + a multi-arch manifest |
