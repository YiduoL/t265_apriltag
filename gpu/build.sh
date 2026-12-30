#!/bin/bash
# Builds gpu/libtagcuda.so, the GPU (CUDA) AprilTag detector used by tag_detector_node.py with detector:=cuda.
#
# For a Jetson with JetPack 5.1.x (CUDA 11.4). Needs g++ and the CUDA toolkit that JetPack installs; nothing
# is installed system-wide. NVIDIA's cuAprilTags library is downloaded into gpu/third_party/ (it is under the
# NVIDIA Isaac ROS software license, so it is not part of this repository).
#
#   ./gpu/build.sh
set -euo pipefail
cd "$(dirname "$0")"

CUDA=${CUDA_HOME:-/usr/local/cuda}
BASE=https://raw.githubusercontent.com/NVIDIA-ISAAC-ROS/isaac_ros_nitros/v2.1.0/isaac_ros_nitros/lib/cuapriltags
LFS=https://media.githubusercontent.com/media/NVIDIA-ISAAC-ROS/isaac_ros_nitros/v2.1.0/isaac_ros_nitros/lib/cuapriltags
LIB_SHA256=6b5d37afc13c72913bd96d576ae876ba2d4fe16bb1d0807fe4087f2995e69956

[ "$(uname -m)" = aarch64 ] || { echo "this build is for a Jetson (aarch64), not $(uname -m)" >&2; exit 1; }
[ -f "$CUDA/include/cuda_runtime.h" ] || { echo "CUDA toolkit not found in $CUDA (set CUDA_HOME)" >&2; exit 1; }

mkdir -p third_party
[ -f third_party/cuAprilTags.h ] || curl -fsSL -o third_party/cuAprilTags.h "$BASE/cuapriltags/cuAprilTags.h"
[ -f third_party/libcuapriltags.a ] ||
    curl -fsSL -o third_party/libcuapriltags.a "$LFS/lib_aarch64_jetpack51/libcuapriltags.a"
echo "$LIB_SHA256  third_party/libcuapriltags.a" | sha256sum -c - >/dev/null ||
    { echo "third_party/libcuapriltags.a is not the expected file, delete it and run again" >&2; exit 1; }

g++ -O2 -std=c++14 -fPIC -shared -Wall -o libtagcuda.so tagcuda.cpp \
    -I"$CUDA/include" -Ithird_party third_party/libcuapriltags.a \
    -L"$CUDA/lib64" -lnppig -lnppidei -lnppif -lnppist -lnppisu -lnppial -lnppitc -lnppicc -lnppim -lnppc \
    -lcublas -lcudart \
    -Wl,-rpath,"$CUDA/lib64" -Wl,--no-undefined
echo "built $(pwd)/libtagcuda.so"
