#!/bin/bash
set -eu
cd -- "$(dirname -- "$0")"
# SM120's FP4 conversion instructions require an architecture-specific target.
nvcc -O3 -std=c++17 -gencode arch=compute_120a,code=sm_120a -shared -Xcompiler=-fPIC kernels.cu -o kernels.so.tmp
mv -f kernels.so.tmp kernels.so
