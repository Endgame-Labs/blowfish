#!/usr/bin/env bash
# Round SF2, on the PL2 box (Ubuntu 24.04 arm64, m7gd.2xlarge), after ec2_setup.sh. Subcommands:
#   env                write ~/.pl_env (PL_BUCKET must be set in the environment)
#   build ARM DIR      release build of the tree in DIR into ~/bin/blowfish-ARM (shared target dir)
#   data               fetch NQ's queries and truth from the retained fixture, and prepare NB1 (download + prepare + truth_all)
#   stores             copy the NQ store for both arms, then load NB1 for `base` and copy it for `cand`
set -uo pipefail
cd "$HOME"
case $1 in
env)
  : "${PL_BUCKET:?set PL_BUCKET to the measurement bucket}"
  cat > ~/.pl_env <<EOT
export PL_BUCKET=$PL_BUCKET
export PL_PREFIX=tmp/sf2/base
export PATH=\$HOME/.local/bin:\$HOME/.cargo/bin:/usr/local/bin:\$PATH
export AWS_DEFAULT_REGION=us-west-2
EOT
  ;;
build)
  source ~/.cargo/env
  export CC=clang-19 CXX=clang++-19 CARGO_TARGET_DIR=$HOME/target
  export RUSTFLAGS="-C target-cpu=neoverse-v1 -C link-arg=/usr/lib/llvm-19/lib/clang/19/lib/linux/libclang_rt.builtins-aarch64.a"
  mkdir -p ~/bin
  ( cd "$3" && cargo build --release -p blowfish 2>&1 | tail -3 ) && cp "$HOME/target/release/blowfish" "$HOME/bin/blowfish-$2" && echo "built $2"
  ;;
data)
  source ~/.pl_env
  mkdir -p /mnt/nvme/data /mnt/nvme/nb1
  aws s3 cp --only-show-errors s3://$PL_BUCKET/tmp/nq-fixture-v019/data/queries.npy /mnt/nvme/data/queries.npy
  aws s3 cp --only-show-errors s3://$PL_BUCKET/tmp/nq-fixture-v019/data/truth.npy /mnt/nvme/data/truth.npy
  ( cd ~/src/bench/filtered && uv sync --group others >/dev/null 2>&1; ./download.sh /mnt/nvme/nb1 && uv run python prepare.py /mnt/nvme/nb1 && uv run python truth_all.py /mnt/nvme/nb1 ) && echo "nb1 data ready"
  ;;
stores)
  source ~/.pl_env
  for arm in base cand; do
    aws s3 sync --only-show-errors s3://$PL_BUCKET/tmp/nq-fixture-v019/store s3://$PL_BUCKET/tmp/sf2/$arm/store &
  done
  wait; echo "nq stores copied"
  ;;
esac
