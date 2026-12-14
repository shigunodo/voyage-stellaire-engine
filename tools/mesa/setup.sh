#!/usr/bin/env bash
# Prepare MESA r26.04.1 + MESA SDK 26.6.1 in ~/mesa-stack, link them from external/ and build.
# Beforehand (once, needs sudo):  sudo apt install -y tcsh libx11-dev zlib1g-dev
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
STACK="${MESA_STACK:-$HOME/mesa-stack}"
SDK_VER=26.6.1
MESA_VER=26.04.1
SDK_URL="https://zenodo.org/records/20598423/files/mesasdk-x86_64-linux-${SDK_VER}.tar.gz?download=1"
MESA_URL="https://zenodo.org/records/19722306/files/mesa-${MESA_VER}.zip?download=1"

for pkg in tcsh libx11-dev zlib1g-dev; do
  dpkg -s "$pkg" >/dev/null 2>&1 || { echo "missing package: $pkg  ->  sudo apt install -y tcsh libx11-dev zlib1g-dev"; exit 1; }
done

mkdir -p "$STACK" && cd "$STACK"
if [ ! -d "mesasdk-${SDK_VER}" ]; then
  [ -f "mesasdk-${SDK_VER}.tar.gz" ] || curl -L -C - -o "mesasdk-${SDK_VER}.tar.gz" "$SDK_URL"
  tar xzf "mesasdk-${SDK_VER}.tar.gz"
fi
if [ ! -d "mesa-${MESA_VER}" ]; then
  curl -L -C - -o "mesa-${MESA_VER}.zip" "$MESA_URL"   # about 2.3 GB; rerunning resumes an interrupted download
  unzip -q "mesa-${MESA_VER}.zip"
  # in case the directory name inside the zip differs from the version
  [ -d "mesa-${MESA_VER}" ] || mv "$(unzip -Z1 "mesa-${MESA_VER}.zip" | head -1 | cut -d/ -f1)" "mesa-${MESA_VER}"
fi

mkdir -p "$ROOT/external"
ln -sfn "$STACK/mesasdk-${SDK_VER}" "$ROOT/external/mesasdk"
ln -sfn "$STACK/mesa-${MESA_VER}" "$ROOT/external/mesa"

# the SDK init script references undefined variables (MANPATH etc.), so set -u is lifted temporarily
set +u
source "$ROOT/tools/mesa/env.sh"
set -u
cd "$MESA_DIR"
./install 2>&1 | tee "$STACK/install.log" | tail -5
grep -q "MESA installation was successful" "$STACK/install.log" && echo "MESA was built successfully"
