# Builds VComm Python runtime shared libraries:
#   - lib/libvcomm_pg_hook.so   (LD_PRELOAD PyTorch ProcessGroupNCCL + DeepEP V1/V2 interceptor)
#   - lib/libvcomm_symm_ep.so   (ConnectX-7 mlx5dv Indirect MKey + CUDA VMM DeepEP backend)

CUDA_HOME      ?= /usr/local/cuda
NCCL_HOME      ?= ../../vcomm_nccl/build
VCOMM_POOL_DIR ?= ../../vcomm_pool
CXX            ?= g++

EXTRA_CXXFLAGS  ?=
EXTRA_INC_FLAGS ?=
EXTRA_LDFLAGS   ?=

CXXFLAGS  := -O3 -std=c++17 -fPIC -shared -Wall -Wno-unused-function $(EXTRA_CXXFLAGS)
INC_FLAGS := -I$(VCOMM_POOL_DIR)/include -I$(NCCL_HOME)/include -I$(CUDA_HOME)/include -I$(CUDA_HOME)/targets/x86_64-linux/include $(EXTRA_INC_FLAGS)
LIB_FLAGS := -L$(VCOMM_POOL_DIR)/build -L$(CUDA_HOME)/lib64 -L$(CUDA_HOME)/lib64/stubs -L$(CUDA_HOME)/targets/x86_64-linux/lib -L$(CUDA_HOME)/targets/x86_64-linux/lib/stubs $(EXTRA_LDFLAGS)

LIBS := lib/libvcomm_pg_hook.so lib/libvcomm_symm_ep.so

.PHONY: all clean

all: $(LIBS)

lib/libvcomm_pg_hook.so: csrc/vcomm_pg_hook.cpp
	@mkdir -p lib
	@if [ -f "$(VCOMM_POOL_DIR)/build/libvcomm_pool.so" ]; then cp -f "$(VCOMM_POOL_DIR)/build/libvcomm_pool.so" lib/libvcomm_pool.so; fi
	$(CXX) $(CXXFLAGS) $< $(INC_FLAGS) $(LIB_FLAGS) -Wl,-rpath,'$$ORIGIN' -Wl,-rpath,$(CUDA_HOME)/lib64 -lvcomm_pool -lcuda -lcudart -libverbs -ldl -lpthread -o $@

lib/libvcomm_symm_ep.so: csrc/vcomm_symm_ep_lib.cpp
	@mkdir -p lib
	$(CXX) $(CXXFLAGS) $< $(INC_FLAGS) $(LIB_FLAGS) -Wl,-rpath,'$$ORIGIN' -Wl,-rpath,$(CUDA_HOME)/lib64 -lcuda -lcudart -libverbs -lmlx5 -lpthread -ldl -o $@

clean:
	rm -rf lib
