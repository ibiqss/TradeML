#!/usr/bin/env bash
set -euo pipefail

SSH_PORT="${SSH_PORT:-48222}"

if [[ "${EUID}" -ne 0 ]]; then
  echo "run as root" >&2
  exit 1
fi

cat >/etc/ssh/sshd_config.d/99-tradebot-hardening.conf <<EOF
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
port = ${SSH_PORT}
backend = systemd
maxretry = 4
findtime = 10m
bantime = 1h
EOF

cat >/usr/local/sbin/tradebot-firewall <<EOF
#!/usr/bin/env bash
set -euo pipefail

while iptables -C INPUT -p tcp -m state --state NEW -m tcp --dport 22 -j ACCEPT 2>/dev/null; do
  iptables -D INPUT -p tcp -m state --state NEW -m tcp --dport 22 -j ACCEPT
done

if ! iptables -C INPUT -p tcp --dport ${SSH_PORT} -m conntrack --ctstate NEW -j ACCEPT 2>/dev/null; then
  iptables -I INPUT 5 -p tcp --dport ${SSH_PORT} -m conntrack --ctstate NEW -j ACCEPT
fi
EOF
chmod 0755 /usr/local/sbin/tradebot-firewall

cat >/etc/systemd/system/tradebot-firewall.service <<'EOF'
[Unit]
Description=TradeBOTU OCI host firewall normalization
After=network-online.target ufw.service
Before=ssh.service
Wants=network-online.target

[Service]
Type=oneshot
ExecStart=/usr/local/sbin/tradebot-firewall
RemainAfterExit=yes

[Install]
WantedBy=multi-user.target
EOF

ufw --force delete limit 22/tcp >/dev/null 2>&1 || true
systemctl daemon-reload
systemctl enable --now tradebot-firewall.service
systemctl restart fail2ban
systemctl restart ssh.service

echo "FINALIZE_OK ssh_port=${SSH_PORT}"
/usr/sbin/sshd -T | grep -E '^(port|permitrootlogin|passwordauthentication|kbdinteractiveauthentication|authenticationmethods|allowusers|allowtcpforwarding) '
ss -ltnp | grep sshd
iptables -S INPUT
fail2ban-client status sshd
