CUDA_HOME ?= /usr/local/cuda
CXX       ?= g++
NVCC      ?= $(CUDA_HOME)/bin/nvcc
GPU_ARCH  ?= sm_120

CXXFLAGS  := -O3 -std=c++17 -fPIC -Wall -Wextra -Iinclude -I$(CUDA_HOME)/include
NVCCFLAGS := -ccbin $(CXX) -O3 -std=c++17 -arch=$(GPU_ARCH) -Xcompiler -fPIC -Iinclude
LDFLAGS   := -L$(CUDA_HOME)/lib64 -lcudart_static -lcuda -libverbs -lmlx5 -lpthread -ldl -lrt

BUILD_DIR := build
LIB_SO    := $(BUILD_DIR)/libvcomm_pool.so

all: $(LIB_SO) $(BUILD_DIR)/test_va_based_imkey $(BUILD_DIR)/test_unified_pool_e2e $(BUILD_DIR)/test_symmep_2node_pool

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/vcomm_pack.o: src/vcomm_pack.cu | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BUILD_DIR)/vcomm_pool.o: src/vcomm_pool.cpp include/vcomm_pool.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(LIB_SO): $(BUILD_DIR)/vcomm_pool.o $(BUILD_DIR)/vcomm_pack.o
	$(CXX) -shared -o $@ $^ $(LDFLAGS)

$(BUILD_DIR)/test_va_based_imkey: tests/test_va_based_imkey.cpp | $(BUILD_DIR)
	$(CXX) -O3 -std=c++17 -Wall -I$(CUDA_HOME)/include $< -o $@ $(LDFLAGS)

$(BUILD_DIR)/test_unified_pool_e2e: tests/test_unified_pool_e2e.cu $(LIB_SO) | $(BUILD_DIR)
	$(NVCC) -ccbin $(CXX) -O3 -std=c++17 -arch=$(GPU_ARCH) -Iinclude $< -L$(BUILD_DIR) -Xlinker -rpath,'$$ORIGIN' -lvcomm_pool $(LDFLAGS) -o $@

$(BUILD_DIR)/test_symmep_2node_pool: tests/test_symmep_2node_pool.cu $(LIB_SO) | $(BUILD_DIR)
	$(NVCC) -ccbin $(CXX) -O3 -std=c++17 -arch=$(GPU_ARCH) -Iinclude $< -L$(BUILD_DIR) -Xlinker -rpath,'$$ORIGIN' -lvcomm_pool $(LDFLAGS) -o $@

clean:
	rm -rf $(BUILD_DIR)

.PHONY: all clean
