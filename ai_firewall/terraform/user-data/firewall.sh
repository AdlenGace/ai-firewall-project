#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# user-data/firewall.sh
# ─────────────────────────────────────────────────────────────────────────────
# Cloud-init script for the AI firewall EC2 instance.
# Runs once at first boot. Logs to /var/log/cloud-init-output.log.
#
# Installs:
#   - Security patches (unattended-upgrades)
#   - Docker + Docker Compose plugin
#   - Node Exporter (host metrics for Prometheus)
#
# Does NOT:
#   - Pull/start the firewall container — we want the deploy pipeline
#     (or a manual step) to do that explicitly, not cloud-init.
# ─────────────────────────────────────────────────────────────────────────────

set -euxo pipefail

# Stop any background apt processes before we run our own.
systemctl stop unattended-upgrades.service || true

# ─── 1. Security-relevant OS hardening ──────────────────────────────────────
export DEBIAN_FRONTEND=noninteractive
apt-get update -y
apt-get upgrade -y
apt-get install -y \
    unattended-upgrades \
    fail2ban \
    ca-certificates \
    curl \
    gnupg \
    lsb-release \
    jq

# Enable automatic security updates.
cat > /etc/apt/apt.conf.d/20auto-upgrades <<'EOF'
APT::Periodic::Update-Package-Lists "1";
APT::Periodic::Download-Upgradeable-Packages "1";
APT::Periodic::AutocleanInterval "7";
APT::Periodic::Unattended-Upgrade "1";
EOF
systemctl enable --now unattended-upgrades

# Disable SSH password auth — key-based only (defense against R-10).
sed -i 's/^#\?PasswordAuthentication.*/PasswordAuthentication no/' /etc/ssh/sshd_config
sed -i 's/^#\?PermitRootLogin.*/PermitRootLogin no/' /etc/ssh/sshd_config
systemctl reload ssh

# fail2ban with default jail — blocks repeat SSH brute-forcers.
systemctl enable --now fail2ban

# ─── 2. Docker installation ─────────────────────────────────────────────────
install -m 0755 -d /etc/apt/keyrings
curl -fsSL https://download.docker.com/linux/ubuntu/gpg | \
    gpg --dearmor -o /etc/apt/keyrings/docker.gpg
chmod a+r /etc/apt/keyrings/docker.gpg

UBUNTU_CODENAME=$(lsb_release -cs)
echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.gpg] \
https://download.docker.com/linux/ubuntu ${UBUNTU_CODENAME} stable" \
  > /etc/apt/sources.list.d/docker.list

apt-get update -y
apt-get install -y \
    docker-ce \
    docker-ce-cli \
    containerd.io \
    docker-buildx-plugin \
    docker-compose-plugin

# Allow ubuntu user to use docker without sudo.
usermod -aG docker ubuntu

systemctl enable --now docker

# ─── 3. Node Exporter (for Prometheus scrape) ───────────────────────────────
# Using the official binary, verified by SHA-256, pinned version.
NODE_EXPORTER_VERSION="1.8.2"
NODE_EXPORTER_SHA256="6809dd0b3ec45fd6e992c19071d6b5253aed3ead7bf0686885a51d85c6643c66"

useradd --no-create-home --shell /bin/false node_exporter || true

cd /tmp
curl -fsSLO "https://github.com/prometheus/node_exporter/releases/download/v${NODE_EXPORTER_VERSION}/node_exporter-${NODE_EXPORTER_VERSION}.linux-amd64.tar.gz"
echo "${NODE_EXPORTER_SHA256}  node_exporter-${NODE_EXPORTER_VERSION}.linux-amd64.tar.gz" | sha256sum -c -

tar xzf "node_exporter-${NODE_EXPORTER_VERSION}.linux-amd64.tar.gz"
install -m 0755 -o node_exporter -g node_exporter \
    "node_exporter-${NODE_EXPORTER_VERSION}.linux-amd64/node_exporter" \
    /usr/local/bin/node_exporter
rm -rf "node_exporter-${NODE_EXPORTER_VERSION}.linux-amd64"*

cat > /etc/systemd/system/node_exporter.service <<'EOF'
[Unit]
Description=Node Exporter
After=network-online.target
Wants=network-online.target

[Service]
User=node_exporter
Group=node_exporter
Type=simple
ExecStart=/usr/local/bin/node_exporter \
    --web.listen-address=:9100 \
    --collector.systemd
Restart=on-failure
RestartSec=5

# Hardening
NoNewPrivileges=yes
ProtectSystem=strict
ProtectHome=yes
PrivateTmp=yes

[Install]
WantedBy=multi-user.target
EOF

systemctl daemon-reload
systemctl enable --now node_exporter

# ─── 4. Workspace for the firewall deployment ───────────────────────────────
mkdir -p /opt/ai-firewall
chown ubuntu:ubuntu /opt/ai-firewall

# Log a readiness marker the operator can grep for after first boot.
echo "cloud-init-firewall-ready $(date --utc -Iseconds)" \
    >> /var/log/cloud-init-output.log
