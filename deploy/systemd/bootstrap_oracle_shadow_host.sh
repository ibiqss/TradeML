#!/usr/bin/env bash
set -euo pipefail

SSH_PORT="${SSH_PORT:-48222}"

if [[ "${EUID}" -ne 0 ]]; then
  echo "run as root" >&2
  exit 1
fi

export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y --no-install-recommends \
  ca-certificates curl fail2ban jq unattended-upgrades ufw

# Keep 22 during the migration. It is removed only after the high-port login is
# verified from outside the host.
install -d -m 0755 /etc/ssh/sshd_config.d
cat >/etc/ssh/sshd_config.d/99-tradebot-hardening.conf <<EOF
Port 22
Port ${SSH_PORT}
PermitRootLogin no
PasswordAuthentication no
KbdInteractiveAuthentication no
PubkeyAuthentication yes
AuthenticationMethods publickey
PermitEmptyPasswords no
MaxAuthTries 3
LoginGraceTime 20
X11Forwarding no
AllowAgentForwarding no
AllowTcpForwarding local
AllowUsers ubuntu
ClientAliveInterval 300
ClientAliveCountMax 2
EOF

/usr/sbin/sshd -t

cat >/etc/fail2ban/jail.d/tradebot-sshd.local <<EOF
[sshd]
enabled = true
port = 22,${SSH_PORT}
backend = systemd
maxretry = 4
findtime = 10m
bantime = 1h
EOF

ufw --force reset
ufw default deny incoming
ufw default allow outgoing
ufw limit 22/tcp comment 'SSH migration only'
ufw limit "${SSH_PORT}/tcp" comment 'TradeBOTU SSH'
ufw --force enable

systemctl enable --now fail2ban
systemctl enable --now unattended-upgrades
# Ubuntu 24.04 enables ssh.socket by default; socket activation would otherwise
# keep listening only on port 22 and ignore the additional Port directive.
systemctl disable ssh.socket
systemctl stop ssh.socket
systemctl enable --now ssh.service

# OCI Ubuntu images ship an INPUT reject before UFW's chains. Keep an explicit
# high-port accept ahead of that reject during migration.
if ! iptables -C INPUT -p tcp --dport "${SSH_PORT}" -m conntrack --ctstate NEW -j ACCEPT 2>/dev/null; then
  iptables -I INPUT 5 -p tcp --dport "${SSH_PORT}" -m conntrack --ctstate NEW -j ACCEPT
fi

if ! id tradebot >/dev/null 2>&1; then
  useradd --system --create-home --home-dir /var/lib/tradebot \
    --shell /usr/sbin/nologin tradebot
fi
install -d -o tradebot -g tradebot -m 0750 /opt/tradebot
install -d -o tradebot -g tradebot -m 0750 /var/lib/tradebot/runtime
install -d -o tradebot -g tradebot -m 0750 /var/log/tradebot

if ! swapon --show=NAME --noheadings | grep -q .; then
  if [[ ! -e /swapfile ]]; then
    fallocate -l 2G /swapfile
    chmod 0600 /swapfile
    mkswap /swapfile
  fi
  swapon /swapfile
  grep -q '^/swapfile ' /etc/fstab || echo '/swapfile none swap sw 0 0' >>/etc/fstab
fi

cat >/etc/sysctl.d/99-tradebot-host.conf <<'EOF'
kernel.dmesg_restrict = 1
kernel.kptr_restrict = 2
kernel.unprivileged_bpf_disabled = 1
net.ipv4.conf.all.accept_redirects = 0
net.ipv4.conf.default.accept_redirects = 0
net.ipv4.conf.all.send_redirects = 0
net.ipv4.conf.default.send_redirects = 0
net.ipv4.conf.all.accept_source_route = 0
net.ipv4.conf.default.accept_source_route = 0
net.ipv4.tcp_syncookies = 1
EOF
sysctl --system >/dev/null

echo "BOOTSTRAP_OK ssh_ports=22,${SSH_PORT}"
sshd -T | grep -E '^(port|permitrootlogin|passwordauthentication|kbdinteractiveauthentication|authenticationmethods|allowusers|allowtcpforwarding) '
ufw status verbose
systemctl is-active fail2ban unattended-upgrades
swapon --show
