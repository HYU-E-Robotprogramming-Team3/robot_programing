#!/usr/bin/env bash
# One-shot setup for Ubuntu 22.04 / 24.04 (x86_64, NVIDIA GPU).
#
#   bash setup_ubuntu.sh            # venv + PyTorch + rasterizer build
#   bash setup_ubuntu.sh --udev     # also install RealSense USB permissions (sudo)
#
# Needs: NVIDIA driver, CUDA toolkit (nvcc) with the SAME major version as the
# PyTorch build (default cu128 -> CUDA 12.x), python3-venv, git, build-essential.
# Override: PYTHON=python3.11 TORCH_CUDA=cu126 bash setup_ubuntu.sh
set -euo pipefail
cd "$(dirname "$0")"
HERE="$(pwd)"
PYTHON="${PYTHON:-python3}"
TORCH_CUDA="${TORCH_CUDA:-cu128}"

say() { echo -e "\n\033[1;32m==> $*\033[0m"; }
die() { echo -e "\n\033[1;31mERROR: $*\033[0m" >&2; exit 1; }

# ------------------------------------------------------------------ checks
command -v git >/dev/null || die "git missing:  sudo apt install git"
command -v "$PYTHON" >/dev/null || die "$PYTHON missing"
PYV=$("$PYTHON" -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")')
case "$PYV" in 3.10|3.11|3.12) ;; *) echo "WARNING: Python $PYV - pyrealsense2 wheels exist for 3.10-3.12; use PYTHON=python3.12 if install fails";; esac
"$PYTHON" -c "import venv, ensurepip" 2>/dev/null || die "venv missing:  sudo apt install python${PYV}-venv"
nvidia-smi >/dev/null 2>&1 || die "NVIDIA driver not working (nvidia-smi failed)"

if [ -z "${CUDA_HOME:-}" ]; then
  if command -v nvcc >/dev/null; then CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"
  elif [ -x /usr/local/cuda/bin/nvcc ]; then CUDA_HOME=/usr/local/cuda
  else die "nvcc not found. Install the CUDA toolkit 12.x (https://developer.nvidia.com/cuda-downloads) or set CUDA_HOME"; fi
fi
export CUDA_HOME PATH="$CUDA_HOME/bin:$PATH"
NVCC_VER=$(nvcc --version | sed -n 's/.*release \([0-9]*\)\.\([0-9]*\).*/\1.\2/p')
echo "CUDA toolkit: $NVCC_VER at $CUDA_HOME   PyTorch build: $TORCH_CUDA   Python: $PYV"

# ------------------------------------------------------------------ venv + python packages
say "virtualenv (.venv)"
[ -d .venv ] || "$PYTHON" -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
pip install -U pip setuptools wheel ninja
say "PyTorch ($TORCH_CUDA)"
pip install torch torchvision --index-url "https://download.pytorch.org/whl/$TORCH_CUDA"
pip install -r requirements.txt

TORCH_CU=$(python -c "import torch; print(torch.version.cuda)")
[ "${TORCH_CU%%.*}" = "${NVCC_VER%%.*}" ] || die "PyTorch is built for CUDA $TORCH_CU but nvcc is $NVCC_VER (major versions must match). Use TORCH_CUDA=cu1xx matching your toolkit."
python -c "import torch; assert torch.cuda.is_available(), 'torch cannot see the GPU'" || die "PyTorch cannot use the GPU"

# ------------------------------------------------------------------ rasterizer (MonoGS fork) + simple-knn
say "fetching rasterizer sources (MonoGS submodules)"
mkdir -p third_party
if [ ! -d third_party/MonoGS ]; then
  git clone --recursive https://github.com/muskie82/MonoGS.git third_party/MonoGS
fi
SUB="$HERE/third_party/MonoGS/submodules"

# simple-knn uses FLT_MAX without <cfloat>: fails with recent GCC/CUDA on Linux
grep -q "#include <cfloat>" "$SUB/simple-knn/simple_knn.cu" || \
  sed -i 's|#include "simple_knn.h"|#include "simple_knn.h"\n#include <cfloat>|' "$SUB/simple-knn/simple_knn.cu"

if [ -z "${TORCH_CUDA_ARCH_LIST:-}" ]; then
  TORCH_CUDA_ARCH_LIST=$(python -c "import torch; c=torch.cuda.get_device_capability(); print(f'{c[0]}.{c[1]}')")
fi
export TORCH_CUDA_ARCH_LIST MAX_JOBS="${MAX_JOBS:-$(nproc)}"
say "building CUDA extensions for sm_${TORCH_CUDA_ARCH_LIST/./}"
pip install --no-build-isolation "$SUB/simple-knn"
pip install --no-build-isolation "$SUB/diff-gaussian-rasterization"

# ------------------------------------------------------------------ RealSense permissions (optional)
if [ "${1:-}" = "--udev" ]; then
  say "RealSense udev rules (sudo)"
  sudo curl -fsSL -o /etc/udev/rules.d/99-realsense-libusb.rules \
    https://raw.githubusercontent.com/IntelRealSense/librealsense/master/config/99-realsense-libusb.rules
  sudo udevadm control --reload-rules && sudo udevadm trigger
  echo "Unplug and re-plug the RealSense."
fi

# ------------------------------------------------------------------ check
say "self-check"
python - <<'EOF'
import torch, cv2, simple_knn._C, diff_gaussian_rasterization  # noqa
x = torch.rand(1000, 3, device="cuda")
print("GPU:", torch.cuda.get_device_name(0), "| knn ok:", simple_knn._C.distCUDA2(x).shape[0] == 1000,
      "| aruco:", hasattr(cv2, "aruco"))
try:
    import pyrealsense2 as rs
    print("RealSense devices:", [d.get_info(rs.camera_info.name) for d in rs.context().query_devices()] or "none connected")
except Exception as e:
    print("pyrealsense2:", e)
EOF
say "done.  Test without hardware:  ./run_synthetic.sh      With RealSense:  ./run_realsense.sh"
