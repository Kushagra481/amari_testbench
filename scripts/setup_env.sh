#!/usr/bin/env bash
# Create the Linux/WSL2 environment for the SLAM pipeline and build the C++ core.
# Needs: uv, g++, an NVIDIA driver. No CUDA toolkit is needed, because gsplat is
# installed from a prebuilt wheel that matches this exact torch version.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
AMARI_HOME="${AMARI_HOME:-$HOME/amari}"
export VIRTUAL_ENV="$AMARI_HOME/venv"
PY="$VIRTUAL_ENV/bin/python"

export PATH="$HOME/.local/bin:$PATH"  # Where the uv installer puts it.

for tool in uv g++ nvidia-smi; do
    command -v "$tool" > /dev/null || {
        echo "error: '$tool' not found. uv: https://docs.astral.sh/uv/  g++: sudo apt install g++  nvidia-smi: NVIDIA driver" >&2
        exit 1
    }
done

mkdir -p "$AMARI_HOME"
[ -x "$PY" ] || uv venv -q --python 3.10 "$VIRTUAL_ENV"

uv pip install -q torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu124
uv pip install -q --no-deps "gsplat==1.4.0+pt24cu124" --index-url https://docs.gsplat.studio/whl/pt24cu124
uv pip install -q -r "$ROOT/requirements-slam.txt"

# Build outside the source tree: /mnt/c is slow, and build files are disposable.
# --fresh: another copy of the repository may have used the same directory.
"$VIRTUAL_ENV/bin/cmake" --fresh -S "$ROOT/cpp" -B "$AMARI_HOME/build" -G Ninja \
    -DCMAKE_MAKE_PROGRAM="$VIRTUAL_ENV/bin/ninja" -DPython_EXECUTABLE="$PY" \
    -Dpybind11_DIR="$("$PY" -m pybind11 --cmakedir)"
"$VIRTUAL_ENV/bin/cmake" --build "$AMARI_HOME/build"
"$VIRTUAL_ENV/bin/cmake" --install "$AMARI_HOME/build"

"$PY" - <<'PYTHON'
import torch
from gsplat import rasterization

d = "cuda"
K = torch.tensor([[[50.0, 0, 32], [0, 50, 32], [0, 0, 1]]], device=d)
image, _, _ = rasterization(
    torch.tensor([[0, 0, 2.0]], device=d), torch.tensor([[1.0, 0, 0, 0]], device=d),
    torch.full((1, 3), 0.1, device=d), torch.ones(1, device=d), torch.ones(1, 3, device=d),
    torch.eye(4, device=d)[None], K, 64, 64,
)
assert image.max() > 0.5, "gsplat rendered an empty image"
print("OK:", torch.__version__, torch.cuda.get_device_name(0))
PYTHON
