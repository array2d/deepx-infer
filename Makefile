PYTHON ?= python3
CUDA_HOME ?= /usr/local/cuda
KVSPACE_LIBRARY ?= $(abspath target/kvspace-v0.3.34/build-library)
TILELANG_LIBRARY := $(abspath target)
export CUDA_HOME KVSPACE_LIBRARY TILELANG_LIBRARY

build: target/libinference.so
	cargo build --release --locked

target/libinference.so: tilelang_kernels/projection_attention.py
	mkdir -p target
	$(PYTHON) $<
	root=$$($(PYTHON) -c 'import importlib.util, pathlib; print(pathlib.Path(importlib.util.find_spec("tilelang").origin).parent)') && \
	$(CUDA_HOME)/bin/nvcc --shared --cudart shared -Xcompiler -fPIC -arch=native -O3 -std=c++17 -I$$root/src -I$$root/3rdparty/cutlass/include target/inference.cu -o $@

test: target/libinference.so
	cargo test --locked --release

.PHONY: build test

verify: build test
	$(PYTHON) tests/qwen2_generation.py "$(MODEL_DIRECTORY)"

verify-cache: build test
	$(PYTHON) tests/key_value_cache.py "$(MODEL_DIRECTORY)"

.PHONY: verify verify-cache
