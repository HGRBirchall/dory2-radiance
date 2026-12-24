#!/bin/sh
# Needs ROCm 7.2 (hip-dev, rocm-llvm, rocm-device-libs), g++-14 and Radiance's plugin headers.
# usage: RADIANCE_INCLUDE=<dir holding rad_abi.h and arch/> ./build.sh OUT_DIR
set -e
OUT=${1:-out}; ROCM=${ROCM_PATH:-/opt/rocm}; HERE=$(dirname "$0")
mkdir -p "$OUT/architectures" "$OUT/kernels"
g++-14 -std=c++20 -O2 -fPIC -shared -I"$RADIANCE_INCLUDE" -I"$ROCM/include" -o "$OUT/architectures/dory2.so" "$HERE/dory2.cpp"
"$ROCM/llvm/bin/clang++" -x hip --rocm-path="$ROCM" --offload-arch=gfx1201 -O3 -DNDEBUG -ffp-contract=off -mllvm -amdgpu-enable-vopd=true \
  --no-offload-compress -std=c++20 -fPIC -shared -I"$RADIANCE_INCLUDE" -I"$ROCM/include" -L"$ROCM/lib" -lamdhip64 \
  -o "$OUT/kernels/dory_kernels.so" "$HERE/dory_kernels.hip"
