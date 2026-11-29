#!/bin/bash
# Round WS1: toolchain on a fresh Ubuntu 24.04 arm64 instance (run as the ubuntu user).
set -euo pipefail
sudo apt-get update -qq
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq build-essential clang-19 cmake pkg-config libssl-dev python3 python3-venv git curl rsync >/dev/null
curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal >/dev/null
# NumKong's SME kernels reference a symbol this CPU never executes; link a stub.
printf 'unsigned long __arm_get_current_vg(void){return 0;}\n' > "$HOME/vg_stub.c"
clang-19 -c -o "$HOME/vg_stub.o" "$HOME/vg_stub.c"
echo ok
