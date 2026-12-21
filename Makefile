PYTHON ?= python3
CUDA_HOME ?= /usr/local/cuda
KVSPACE_COMMIT := 49f1765299bda13251fe88db4c6547f42e8e8138
KVSPACE_SOURCE := $(abspath target/kvspace-$(KVSPACE_COMMIT))
KVSPACE_LIBRARY ?= $(KVSPACE_SOURCE)/build-library
ARCHITECTURES ?= sm75 sm80 sm90 sm100
KERNEL_LIBRARIES := $(foreach architecture,$(ARCHITECTURES),target/rwkernel/$(architecture)/libinference.so)
KERNEL_SOURCES := $(shell find rwkernel -name '*.py')
export CUDA_HOME KVSPACE_LIBRARY

kernels: $(KERNEL_LIBRARIES)

.DEFAULT_GOAL := build

build: kernels $(KVSPACE_LIBRARY)/libkvspace.so.2
	cargo build --release --locked

$(KVSPACE_SOURCE)/build-library/libkvspace.so.2:
	git init -q "$(KVSPACE_SOURCE)"
	git -C "$(KVSPACE_SOURCE)" fetch --depth 1 https://github.com/array2d/kvspace.git $(KVSPACE_COMMIT)
	git -C "$(KVSPACE_SOURCE)" checkout --detach $(KVSPACE_COMMIT)
	bash "$(KVSPACE_SOURCE)/ci/deps.sh"
	cmake -S "$(KVSPACE_SOURCE)" -B "$(KVSPACE_SOURCE)/build-library" -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
	cmake --build "$(KVSPACE_SOURCE)/build-library" --target kvspace -j

.SECONDARY: $(KERNEL_LIBRARIES:libinference.so=inference.cu)

target/rwkernel/sm%/inference.cu: $(KERNEL_SOURCES)
	mkdir -p $(@D)
	$(PYTHON) -m rwkernel.build sm$* $@

target/rwkernel/sm%/libinference.so: target/rwkernel/sm%/inference.cu Makefile
	root=$$($(PYTHON) -c 'import importlib.util, pathlib; print(pathlib.Path(importlib.util.find_spec("tilelang").origin).parent)') && \
	$(CUDA_HOME)/bin/nvcc --shared --cudart shared -Xcompiler -fPIC -gencode 'arch=compute_$*,code=[sm_$*,compute_$*]' -O3 -std=c++17 -I$$root/src -I$$root/3rdparty/cutlass/include $(@D)/inference.cu -l:libcuda.so.1 -o $@.new
	mv $@.new $@

test: kernels $(KVSPACE_LIBRARY)/libkvspace.so.2
	$(PYTHON) -m unittest discover -s tests -p kernel_resolution.py
	$(PYTHON) -m unittest discover -s tests -p test_context_decode.py
	cargo test --locked --release

.PHONY: build test kernels

verify: build test
	$(PYTHON) tests/qwen3_generation.py "$(MODEL_DIRECTORY)"

verify-device-sharing: build test
	$(PYTHON) tests/device_sharing.py "$(MODEL_DIRECTORY)"

verify-cache: build test
	$(PYTHON) tests/key_value_cache.py "$(MODEL_DIRECTORY)"

.PHONY: verify verify-cache verify-device-sharing
