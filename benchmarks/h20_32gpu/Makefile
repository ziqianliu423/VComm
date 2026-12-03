CUDA_HOME      ?= /usr/local/cuda
CXX            ?= g++
NVCC           ?= $(CUDA_HOME)/bin/nvcc
GPU_ARCH       ?= sm_90
VCOMM_HOME     ?= /opt/vcomm
REPO_ROOT      := $(abspath ../..)

# Prefer /opt/vcomm inside the turnkey Docker image; fall back to local build tree
ifneq ($(wildcard $(VCOMM_HOME)/lib/libvcomm_pool.so),)
  POOL_INC := $(VCOMM_HOME)/include
  POOL_LIB := $(VCOMM_HOME)/lib
else
  POOL_INC := $(REPO_ROOT)/vcomm_pool/include
  POOL_LIB := $(REPO_ROOT)/vcomm_pool/build
endif

NVCCFLAGS := -ccbin $(CXX) -O3 -std=c++17 -arch=$(GPU_ARCH) -I$(POOL_INC) -I$(CUDA_HOME)/include
LDFLAGS   := -L$(POOL_LIB) -L$(CUDA_HOME)/lib64 -L$(CUDA_HOME)/lib64/stubs \
             -Xlinker -rpath,$(POOL_LIB) -lvcomm_pool -lcuda -lcudart -libverbs -lmlx5 -lpthread -ldl

OUT_BIN ?= /tmp/eval_sec6_checks
FENCE_BIN ?= /tmp/eval_hw_fencing

all: $(OUT_BIN) $(FENCE_BIN)

$(OUT_BIN): eval_sec6_checks.cu
	$(NVCC) $(NVCCFLAGS) $< $(LDFLAGS) -o $@

$(FENCE_BIN): eval_hw_fencing.cu
	$(NVCC) $(NVCCFLAGS) $< $(LDFLAGS) -o $@

clean:
	rm -f $(OUT_BIN) $(FENCE_BIN) eval_sec6_checks eval_hw_fencing

.PHONY: all clean
