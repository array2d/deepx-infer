PYTHON ?= python3
CUDA_HOME ?= /usr/local/cuda
KVSPACE_COMMIT := a4c0b1398ab8542e47f0ac0c15ed134c9b40fc1f
KVSPACE_SOURCE := $(abspath target/kvspace-$(KVSPACE_COMMIT))
KVSPACE_LIBRARY := $(KVSPACE_SOURCE)/build-library
KVLANGXVALUE_COMMIT := 5e8c3425c8c11f0cbb29b38ea28a05532b1828aa
KVLANGXVALUE_SOURCE := $(abspath target/kvlangxvalue-$(KVLANGXVALUE_COMMIT))
KVLANGXVALUE_HEADER := $(KVLANGXVALUE_SOURCE)/include/kvlangxvalue/kvlangxvalue.h
HEAP_COMMIT := bdefdf3b5e823d05b6e44fd63e03410e19411591
HEAP_SOURCE := $(abspath target/deepx-heap-cuda-$(HEAP_COMMIT))
HEAP_LIBRARY := $(HEAP_SOURCE)/build-library
STORAGE_LIBRARIES := $(KVSPACE_LIBRARY)/libkvspace.so.4 $(KVSPACE_LIBRARY)/libdeepx_xvalue.a $(HEAP_LIBRARY)/libdeepx_heap_cuda.a
ARCHITECTURES ?= sm75 sm80 sm90 sm100
KERNEL_LIBRARIES := $(foreach architecture,$(ARCHITECTURES),target/rwkernel/$(architecture)/libinference.so)
KERNEL_SOURCES := $(shell find rwkernel -name '*.py' -o -name '*.cuh')
export CUDA_HOME KVSPACE_LIBRARY HEAP_LIBRARY

kernels: $(KERNEL_LIBRARIES)

.DEFAULT_GOAL := build

build: kernels $(STORAGE_LIBRARIES)
	cargo build --release --locked

$(HEAP_SOURCE)/include/deepx_heap_cuda.h:
	git init -q "$(HEAP_SOURCE)"
	git -C "$(HEAP_SOURCE)" fetch --depth 1 https://github.com/array2d/deepx-heap-cuda.git $(HEAP_COMMIT)
	git -C "$(HEAP_SOURCE)" checkout --detach $(HEAP_COMMIT)

$(HEAP_LIBRARY)/libdeepx_heap_cuda.a: $(HEAP_SOURCE)/include/deepx_heap_cuda.h
	cmake -S "$(HEAP_SOURCE)" -B "$(HEAP_LIBRARY)" -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
	cmake --build "$(HEAP_LIBRARY)" --target deepx_heap_cuda -j

$(KVSPACE_SOURCE)/include/kvspace/kvspace.h:
	git init -q "$(KVSPACE_SOURCE)"
	git -C "$(KVSPACE_SOURCE)" fetch --depth 1 https://github.com/array2d/kvspace.git $(KVSPACE_COMMIT)
	git -C "$(KVSPACE_SOURCE)" checkout --detach $(KVSPACE_COMMIT)

$(KVSPACE_LIBRARY)/libkvspace.so.4: $(KVSPACE_SOURCE)/include/kvspace/kvspace.h
	bash "$(KVSPACE_SOURCE)/ci/deps.sh"
	cmake -S "$(KVSPACE_SOURCE)" -B "$(KVSPACE_LIBRARY)" -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
	cmake --build "$(KVSPACE_LIBRARY)" --target kvspace -j

$(KVLANGXVALUE_HEADER):
	git init -q "$(KVLANGXVALUE_SOURCE)"
	git -C "$(KVLANGXVALUE_SOURCE)" fetch --depth 1 https://github.com/array2d/kvlangxvalue.git $(KVLANGXVALUE_COMMIT)
	git -C "$(KVLANGXVALUE_SOURCE)" checkout --detach $(KVLANGXVALUE_COMMIT)

$(KVSPACE_LIBRARY)/libdeepx_xvalue.a: src/storage/kvspace/xvalue.c $(KVLANGXVALUE_HEADER) $(KVSPACE_SOURCE)/include/kvspace/kvspace.h $(HEAP_SOURCE)/include/deepx_heap_cuda.h Makefile
	mkdir -p "$(@D)"
	$(CC) -std=c11 -O3 -fPIC -fvisibility=hidden -I"$(KVLANGXVALUE_SOURCE)/include" -I"$(KVSPACE_SOURCE)/include" -I"$(HEAP_SOURCE)/include" -c "$<" -o "$(@D)/xvalue.o"
	$(AR) rcs "$@" "$(@D)/xvalue.o"

.SECONDARY: $(KERNEL_LIBRARIES:libinference.so=inference.cu)

target/rwkernel/sm%/inference.cu: $(KERNEL_SOURCES)
	mkdir -p $(@D)
	$(PYTHON) -m rwkernel.build sm$* $@

target/rwkernel/sm%/libinference.so: target/rwkernel/sm%/inference.cu Makefile
	root=$$($(PYTHON) -c 'import importlib.util, pathlib; print(pathlib.Path(importlib.util.find_spec("tilelang").origin).parent)') && \
	$(CUDA_HOME)/bin/nvcc --shared --cudart shared -Xcompiler -fPIC -gencode 'arch=compute_$*,code=[sm_$*,compute_$*]' -O3 -std=c++17 -I$$root/src -I$$root/3rdparty/cutlass/include $(@D)/inference.cu -l:libcuda.so.1 -o $@.new
	mv $@.new $@

test: kernels $(STORAGE_LIBRARIES)
	$(PYTHON) -m unittest discover -s tests -p kernel_resolution.py
	$(PYTHON) -m unittest discover -s tests -p test_context_decode.py
	cargo test --locked --release -- --test-threads=1

.PHONY: build test kernels

verify: build test
	$(PYTHON) tests/qwen3_generation.py "$(MODEL_DIRECTORY)"

verify-device-sharing: build test
	cargo test --locked --release storage::device_memory:: -- --ignored --test-threads=1 --nocapture
	$(PYTHON) tests/device_sharing.py "$(MODEL_DIRECTORY)"

verify-cache: build test
	$(PYTHON) tests/key_value_cache.py "$(MODEL_DIRECTORY)"

.PHONY: verify verify-cache verify-device-sharing
