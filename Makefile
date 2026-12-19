PYTHON ?= python3
CUDA_HOME ?= /usr/local/cuda
KVSPACE_COMMIT := 49f1765299bda13251fe88db4c6547f42e8e8138
KVSPACE_SOURCE := $(abspath target/kvspace-$(KVSPACE_COMMIT))
KVSPACE_LIBRARY ?= $(KVSPACE_SOURCE)/build-library
TILELANG_LIBRARY := $(abspath target)
export CUDA_HOME KVSPACE_LIBRARY TILELANG_LIBRARY

build: target/libinference.so $(KVSPACE_LIBRARY)/libkvspace.so.2
	cargo build --release --locked

$(KVSPACE_SOURCE)/build-library/libkvspace.so.2:
	git init -q "$(KVSPACE_SOURCE)"
	git -C "$(KVSPACE_SOURCE)" fetch --depth 1 https://github.com/array2d/kvspace.git $(KVSPACE_COMMIT)
	git -C "$(KVSPACE_SOURCE)" checkout --detach $(KVSPACE_COMMIT)
	bash "$(KVSPACE_SOURCE)/ci/deps.sh"
	cmake -S "$(KVSPACE_SOURCE)" -B "$(KVSPACE_SOURCE)/build-library" -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
	cmake --build "$(KVSPACE_SOURCE)/build-library" --target kvspace -j

target/libinference.so: tilelang_kernels/projection_attention.py tilelang_kernels/sampling.py tilelang_kernels/decoder.py tilelang_kernels/dflash2.py tilelang_kernels/dspark.py tilelang_kernels/experts.py tilelang_kernels/float8.py tilelang_kernels/deepseek_attention.py tilelang_kernels/quantization.py tilelang_kernels/deepseek_mixing.py
	mkdir -p target
	$(PYTHON) $<
	root=$$($(PYTHON) -c 'import importlib.util, pathlib; print(pathlib.Path(importlib.util.find_spec("tilelang").origin).parent)') && \
	$(CUDA_HOME)/bin/nvcc --shared --cudart shared -Xcompiler -fPIC -arch=native -gencode arch=compute_80,code=sm_80 -O3 -std=c++17 -I$$root/src -I$$root/3rdparty/cutlass/include target/inference.cu -l:libcuda.so.1 -o $@

test: target/libinference.so $(KVSPACE_LIBRARY)/libkvspace.so.2
	cargo test --locked --release

.PHONY: build test

verify: build test
	$(PYTHON) tests/qwen3_generation.py "$(MODEL_DIRECTORY)"

verify-device-sharing: build test
	$(PYTHON) tests/device_sharing.py "$(MODEL_DIRECTORY)"

verify-cache: build test
	$(PYTHON) tests/key_value_cache.py "$(MODEL_DIRECTORY)"

.PHONY: verify verify-cache verify-device-sharing
