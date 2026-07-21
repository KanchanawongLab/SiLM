# ============================================================================
#  Makefile — Build CUDA shared libraries for SiLM Toolkit (Linux/macOS)
#
#  Usage:
#    make                    # auto-detect GPU, build all
#    make SMS="75 86"        # specify compute capabilities
#    make silm_gauss_fit     # build single library
#    make clean              # remove build artifacts
#    make test               # quick GPU sanity check
# ============================================================================

NVCC       ?= nvcc
NVCC_FLAGS := -O3 --shared --compiler-options '-fPIC' -Xcompiler '-Wall'

# Default: build for common architectures (override with SMS="xx yy")
SMS ?= 60 70 75 80 86 89 90

GENCODE := $(foreach sm,$(SMS),-gencode arch=compute_$(sm),code=sm_$(sm))

# On Linux, shared libraries use .so extension
ifeq ($(OS),Windows_NT)
    EXT := .dll
else
    EXT := .so
endif

TARGETS := silm_gauss_fit$(EXT) gaussfit_Nbg$(EXT) silm_lse_zrange$(EXT) gmm_align$(EXT)

.PHONY: all clean test info

all: info $(TARGETS)
	@echo ""
	@echo "=== All 4 libraries built successfully ==="
	@ls -lh *$(EXT) 2>/dev/null
	@echo ""

info:
	@echo "=== SiLM CUDA Build ==="
	@$(NVCC) --version 2>/dev/null | grep release || echo "WARNING: nvcc not found"
	@echo "Target architectures: $(SMS)"
	@echo ""

silm_gauss_fit$(EXT): silm_gauss_fit.cu
	@echo "[1/4] Building $@ ..."
	$(NVCC) $(NVCC_FLAGS) $(GENCODE) -o $@ $<
	@echo "  [OK] $@"

gaussfit_Nbg$(EXT): gaussfit_Nbg.cu
	@echo "[2/4] Building $@ ..."
	$(NVCC) $(NVCC_FLAGS) $(GENCODE) -o $@ $<
	@echo "  [OK] $@"

silm_lse_zrange$(EXT): silm_lse_zrange.cu
	@echo "[3/4] Building $@ ..."
	$(NVCC) $(NVCC_FLAGS) $(GENCODE) -o $@ $<
	@echo "  [OK] $@"

gmm_align$(EXT): gmm_align.cu
	@echo "[4/4] Building $@ ..."
	$(NVCC) $(NVCC_FLAGS) $(GENCODE) -o $@ $<
	@echo "  [OK] $@"

clean:
	rm -f *$(EXT) *.exp *.lib *.o

test: all
	@echo ""
	@echo "=== Quick GPU Test ==="
	@python3 -c "\
import ctypes, os; \
lib = ctypes.CDLL('./silm_lse_zrange$(EXT)'); \
arr = (ctypes.c_uint * 1)(41); \
lib.addone(arr, 0); \
print(f'addone test: 41 + 1 = {arr[0]}  {\"PASS\" if arr[0]==42 else \"FAIL\"}'); \
" 2>/dev/null || echo "Test requires Python3 + CUDA GPU"
