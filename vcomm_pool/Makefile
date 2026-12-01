CUDA_HOME ?= /usr/local/cuda
CXX       ?= g++
NVCC      ?= $(CUDA_HOME)/bin/nvcc
GPU_ARCH  ?= sm_90

EXTRA_CXXFLAGS  ?=
EXTRA_NVCCFLAGS ?=
EXTRA_LDFLAGS   ?=

CUDA_INC_FLAGS := -I$(CUDA_HOME)/include -I$(CUDA_HOME)/targets/x86_64-linux/include
CUDA_LIB_FLAGS := -L$(CUDA_HOME)/lib64 -L$(CUDA_HOME)/lib64/stubs -L$(CUDA_HOME)/targets/x86_64-linux/lib -L$(CUDA_HOME)/targets/x86_64-linux/lib/stubs

CXXFLAGS  := -O3 -std=c++17 -fPIC -Wall -Wextra -Iinclude $(CUDA_INC_FLAGS) $(EXTRA_CXXFLAGS)
NVCCFLAGS := -ccbin $(CXX) -O3 -std=c++17 -arch=$(GPU_ARCH) -Xcompiler -fPIC -Iinclude $(CUDA_INC_FLAGS) $(EXTRA_NVCCFLAGS)
LDFLAGS   := $(CUDA_LIB_FLAGS) -lcudart_static -lcuda -libverbs -lmlx5 -lpthread -ldl -lrt $(EXTRA_LDFLAGS)

BUILD_DIR := build
LIB_SO    := $(BUILD_DIR)/libvcomm_pool.so

all: $(LIB_SO) $(BUILD_DIR)/test_va_based_imkey $(BUILD_DIR)/test_unified_pool_e2e $(BUILD_DIR)/test_symmep_2node_pool

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

# Pure C++ shared library: ZERO custom CUDA kernels, ZERO nvcc / GPU_ARCH coupling!
$(BUILD_DIR)/vcomm_pool.o: src/vcomm_pool.cpp include/vcomm_pool.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(LIB_SO): $(BUILD_DIR)/vcomm_pool.o
	$(CXX) -shared -o $@ $^ $(LDFLAGS)

$(BUILD_DIR)/test_va_based_imkey: tests/test_va_based_imkey.cpp | $(BUILD_DIR)
	$(CXX) -O3 -std=c++17 -Wall $(CUDA_INC_FLAGS) $(EXTRA_CXXFLAGS) $< -o $@ $(LDFLAGS)

$(BUILD_DIR)/test_unified_pool_e2e: tests/test_unified_pool_e2e.cu $(LIB_SO) | $(BUILD_DIR)
	$(NVCC) -ccbin $(CXX) -O3 -std=c++17 -arch=$(GPU_ARCH) $(EXTRA_NVCCFLAGS) -Iinclude $(CUDA_INC_FLAGS) $< -L$(BUILD_DIR) -Xlinker -rpath,'$$ORIGIN' -lvcomm_pool $(LDFLAGS) -o $@

$(BUILD_DIR)/test_symmep_2node_pool: tests/test_symmep_2node_pool.cu $(LIB_SO) | $(BUILD_DIR)
	$(NVCC) -ccbin $(CXX) -O3 -std=c++17 -arch=$(GPU_ARCH) $(EXTRA_NVCCFLAGS) -Iinclude $(CUDA_INC_FLAGS) $< -L$(BUILD_DIR) -Xlinker -rpath,'$$ORIGIN' -lvcomm_pool $(LDFLAGS) -o $@

clean:
	rm -rf $(BUILD_DIR)

.PHONY: all clean
