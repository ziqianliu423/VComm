# VComm Benchmark Suite Makefile
# Builds all 4 hardware evaluation benchmarks:
#   1. vcomm_invariant_rkey_bench  (ConnectX-7 Indirect MKey + UMR + Fencing + CUDA VMM)
#   2. vcomm_symm_ep_bench         (Multi-Node One-Sided Symmetric EP Heap + 32-Layer MoE CUDA Graph)
#   3. vcomm_nccl_e2e_bench        (Multi-Node Bilateral 4-System Benchmark: Destroy / AMem / NCCL / VComm)
#   4. vcomm_colocated_rl_e2e      (3-Node Colocated MoE RL Rollout <-> Train 5-System E2E Benchmark)

CUDA_HOME ?= /usr/local/cuda
NCCL_HOME ?= ../vcomm_nccl/build
CXX       ?= g++
NVCC      ?= $(CUDA_HOME)/bin/nvcc
GPU_ARCH  ?= sm_90

EXTRA_CXXFLAGS  ?=
EXTRA_NVCCFLAGS ?=
EXTRA_INC_FLAGS ?=
EXTRA_LDFLAGS   ?=

CXXFLAGS  := -O3 -std=c++17 -Wall -Wno-unused-function $(EXTRA_CXXFLAGS)
NVCCFLAGS := -ccbin $(CXX) -O3 -std=c++17 -arch=$(GPU_ARCH) $(EXTRA_NVCCFLAGS)

INC_FLAGS := -I$(NCCL_HOME)/include -I$(CUDA_HOME)/include -I$(CUDA_HOME)/targets/x86_64-linux/include $(EXTRA_INC_FLAGS)
LIB_FLAGS := -L$(NCCL_HOME)/lib -L$(CUDA_HOME)/lib64 -L$(CUDA_HOME)/lib64/stubs -L$(CUDA_HOME)/targets/x86_64-linux/lib -L$(CUDA_HOME)/targets/x86_64-linux/lib/stubs $(EXTRA_LDFLAGS)
CXX_RPATH := -Wl,-rpath-link,$(NCCL_HOME)/lib -Wl,-rpath,$(NCCL_HOME)/lib
NVCC_RPATH := -Xlinker -rpath-link,$(NCCL_HOME)/lib -Xlinker -rpath,$(NCCL_HOME)/lib

BINS := vcomm_invariant_rkey_bench \
        vcomm_symm_ep_bench \
        vcomm_nccl_e2e_bench \
        vcomm_colocated_rl_e2e \
        vcomm_hetero_ortho_bench \
        vcomm_p2p_ipc_bench

.PHONY: all clean

all: $(BINS)

vcomm_invariant_rkey_bench: vcomm_invariant_rkey_bench.cpp
	$(CXX) $(CXXFLAGS) $< $(INC_FLAGS) $(LIB_FLAGS) \
		-lcuda -lcudart -libverbs -lmlx5 -lpthread -o $@

vcomm_symm_ep_bench: vcomm_symm_ep_bench.cu
	$(NVCC) $(NVCCFLAGS) $< $(INC_FLAGS) $(LIB_FLAGS) \
		-lcuda -lcudart -libverbs -lmlx5 -lpthread -o $@

vcomm_nccl_e2e_bench: vcomm_nccl_e2e_bench.cpp
	$(NVCC) $(NVCCFLAGS) -x cu $< $(INC_FLAGS) $(LIB_FLAGS) $(NVCC_RPATH) \
		-lnccl -lcudart -ldl -lpthread -o $@

vcomm_colocated_rl_e2e: vcomm_colocated_rl_e2e.cu
	$(NVCC) $(NVCCFLAGS) $< $(INC_FLAGS) $(LIB_FLAGS) $(NVCC_RPATH) \
		-lnccl -lcuda -lcudart -libverbs -lmlx5 -ldl -lpthread -o $@

vcomm_hetero_ortho_bench: vcomm_hetero_ortho_bench.cpp
	$(CXX) $(CXXFLAGS) $< $(INC_FLAGS) $(LIB_FLAGS) $(CXX_RPATH) \
		-lnccl -lcudart -ldl -lpthread -o $@

vcomm_p2p_ipc_bench: vcomm_p2p_ipc_bench.cpp
	$(CXX) $(CXXFLAGS) $< $(INC_FLAGS) $(LIB_FLAGS) \
		-lcuda -lcudart -lpthread -o $@

clean:
	rm -f $(BINS)
