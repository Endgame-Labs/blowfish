#!/usr/bin/env bash
# One-time setup of the benchmark box (Ubuntu 24.04 arm64, m7gd.2xlarge): NVMe at /mnt/nvme, Docker, a Rust
# toolchain, clang 19, and uv. Run as the default user; it uses sudo.
set -euo pipefail
# The instance-store disk is nvme0n1 or nvme1n1 depending on the boot: take the whole disk with no partitions or mounts.
DEV=/dev/$(lsblk -dn -o NAME,TYPE | awk '$2=="disk" && $1 ~ /^nvme/ {print $1}' | while read d; do [ -z "$(lsblk -n -o MOUNTPOINT /dev/$d | tr -d ' \n')" ] && echo $d; done | head -1)
sudo mkfs.xfs -f $DEV >/dev/null
sudo mkdir -p /mnt/nvme && sudo mount -o noatime $DEV /mnt/nvme && sudo chown "$USER" /mnt/nvme
sudo apt-get update -qq
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq docker.io clang-19 build-essential pkg-config libssl-dev cmake \
  python3-venv unzip curl awscli sysstat >/dev/null 2>&1 || sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq docker.io clang-19 build-essential pkg-config libssl-dev cmake python3-venv unzip curl sysstat
sudo usermod -aG docker "$USER"
curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1
curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal >/dev/null 2>&1
sudo sysctl -w vm.swappiness=0 >/dev/null; sudo swapoff -a || true
echo setup-done
