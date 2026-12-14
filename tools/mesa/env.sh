# Environment variables for MESA. Usage:  source tools/mesa/env.sh
# The installation lives on a native Linux file system (~/mesa-stack); building on /mnt/c under WSL is orders of magnitude slower (9P).
# The repository refers to it through the symbolic links external/mesa and external/mesasdk.
export MESA_STACK="${MESA_STACK:-$HOME/mesa-stack}"
export MESASDK_ROOT="$MESA_STACK/mesasdk-26.6.1"
export MESA_DIR="$MESA_STACK/mesa-26.04.1"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export HDF5_USE_FILE_LOCKING=FALSE
source "$MESASDK_ROOT/bin/mesasdk_init.sh"
export PATH="$PATH:$MESA_DIR/scripts/shmesa"
