#!/usr/bin/env bash
# Build and start the web demo on an EC2 instance (Amazon Linux 2023).
# Run on the instance, from the extracted project folder:
#   bash deploy/ec2/setup.sh
# Expects ~/app.env with LLM_PROVIDER and the provider's API key (see README, "Deploy").
# Safe to re-run: it rebuilds the image and replaces the running container.
set -euo pipefail
cd "$(dirname "$0")/../.."

ENV_FILE="${ENV_FILE:-$HOME/app.env}"
[ -f "$ENV_FILE" ] || { echo "Missing $ENV_FILE (LLM_PROVIDER + API key)"; exit 1; }
sed -i 's/\r$//' "$ENV_FILE"   # file written on Windows: drop CRLF, docker would keep the \r

# 1. Docker
if ! command -v docker >/dev/null; then
  sudo dnf install -y docker
  sudo systemctl enable --now docker
fi

# 2. Swap: t3.small has 2 GB of RAM and the model + torch use ~1.5 GB
if ! swapon --show | grep -q /swapfile; then
  sudo fallocate -l 2G /swapfile
  sudo chmod 600 /swapfile
  sudo mkswap /swapfile
  sudo swapon /swapfile
  grep -q /swapfile /etc/fstab || echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
fi

# 3. Build (downloads the model and the dataset) and (re)start on port 80
sudo docker build -t case-agent .
sudo docker rm -f case-agent 2>/dev/null || true
sudo docker run -d --name case-agent --restart unless-stopped -p 80:7860 --env-file "$ENV_FILE" case-agent

echo "Container started. The app takes ~1 min to load the model."
echo "Logs: sudo docker logs -f case-agent"
