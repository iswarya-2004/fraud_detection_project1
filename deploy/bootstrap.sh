#!/usr/bin/env bash
# Step 8.1: prepare a FRESH Ubuntu 22.04 / 24.04 server. Run once, as root:
#
#   scp deploy/bootstrap.sh ubuntu@SERVER:          # from your laptop
#   ssh ubuntu@SERVER 'sudo bash bootstrap.sh'
#
# What it does (safe to run again):
#   1. security updates now + automatic security updates from now on
#   2. Docker Engine + Compose plugin from Docker's official apt repository
#   3. a non-root "deploy" user that may run Docker, logging in with the same SSH keys
#   4. SSH: keys only (no passwords), no root login
#   5. firewall (ufw): allow only 22, 80, 443; fail2ban against SSH password guessing
#   6. swap if the machine has little RAM; /srv/fraud-detection owned by deploy
#
# Your cloud provider usually has a SECOND firewall (Oracle: "security list", AWS:
# "security group"); open 80 and 443 there too. See docs/deployment.md.

set -Eeuo pipefail

DEPLOY_USER="${DEPLOY_USER:-deploy}"
APP_DIR="${APP_DIR:-/srv/fraud-detection}"
# The account you logged in with (its authorized_keys are copied to the deploy user).
LOGIN_USER="${SUDO_USER:-ubuntu}"

log() { printf '\n==> %s\n' "$*"; }
[[ $EUID -eq 0 ]] || { echo "Run as root: sudo bash $0" >&2; exit 1; }
# shellcheck source=/dev/null
. /etc/os-release
[[ "$ID" == ubuntu ]] || { echo "This script supports Ubuntu only (found $ID)" >&2; exit 1; }
export DEBIAN_FRONTEND=noninteractive

log "1/6 System updates + automatic security updates"
apt-get update -q
apt-get upgrade -y -q
apt-get install -y -q ca-certificates curl gnupg ufw fail2ban unattended-upgrades
dpkg-reconfigure -f noninteractive unattended-upgrades
systemctl enable --now unattended-upgrades apt-daily-upgrade.timer

log "2/6 Docker Engine + Compose plugin (official repository)"
if ! command -v docker > /dev/null; then
	install -m 0755 -d /etc/apt/keyrings
	curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
	chmod a+r /etc/apt/keyrings/docker.asc
	echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] \
https://download.docker.com/linux/ubuntu ${VERSION_CODENAME} stable" > /etc/apt/sources.list.d/docker.list
	apt-get update -q
	apt-get install -y -q docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
fi
systemctl enable --now docker
docker --version && docker compose version

log "3/6 Deploy user '${DEPLOY_USER}'"
if ! id "$DEPLOY_USER" > /dev/null 2>&1; then
	useradd --create-home --shell /bin/bash "$DEPLOY_USER"
fi
# The docker group is root-equivalent (Docker can mount the whole disk). It is still
# better than logging in as root: no password, no sudo, and every action is attributable.
usermod -aG docker "$DEPLOY_USER"
home=$(getent passwd "$DEPLOY_USER" | cut -d: -f6)
install -d -m 700 -o "$DEPLOY_USER" -g "$DEPLOY_USER" "$home/.ssh"
src_keys=$(getent passwd "$LOGIN_USER" | cut -d: -f6)/.ssh/authorized_keys
if [[ -f "$src_keys" && ! -s "$home/.ssh/authorized_keys" ]]; then
	install -m 600 -o "$DEPLOY_USER" -g "$DEPLOY_USER" "$src_keys" "$home/.ssh/authorized_keys"
fi
[[ -s "$home/.ssh/authorized_keys" ]] || echo "WARNING: no SSH key for ${DEPLOY_USER} yet (docs/deployment.md)"

log "4/6 SSH: keys only, no root login"
cat > /etc/ssh/sshd_config.d/90-hardening.conf << 'EOF'
PasswordAuthentication no
KbdInteractiveAuthentication no
PermitRootLogin no
EOF
sshd -t  # refuse to continue with a broken config (that could lock you out)
systemctl reload ssh 2> /dev/null || systemctl reload sshd

log "5/6 Firewall: allow 22, 80, 443 only; fail2ban for SSH"
ufw default deny incoming
ufw default allow outgoing
ufw allow OpenSSH
ufw allow 80/tcp
ufw allow 443/tcp
ufw allow 443/udp
ufw --force enable
systemctl enable --now fail2ban
# NOTE: ports PUBLISHED by Docker bypass ufw. docker-compose.prod.yml therefore publishes
# only Caddy (80/443) publicly and MLflow on 127.0.0.1; everything else is unpublished.

log "6/6 Swap + application folder"
mem_mb=$(awk '/MemTotal/ {print int($2/1024)}' /proc/meminfo)
if (( mem_mb < 4096 )) && [[ -z "$(swapon --show)" ]]; then
	fallocate -l 2G /swapfile
	chmod 600 /swapfile
	mkswap /swapfile
	swapon /swapfile
	echo '/swapfile none swap sw 0 0' >> /etc/fstab
	echo "Added 2 GB swap (RAM: ${mem_mb} MB)"
fi
install -d -m 750 -o "$DEPLOY_USER" -g "$DEPLOY_USER" "$APP_DIR"

log "Done. Next: log in as ${DEPLOY_USER} (ssh ${DEPLOY_USER}@<server>) and follow docs/deployment.md"
ufw status verbose
