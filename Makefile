# Arduino UNO Q (Cortex-A53 / Armv8-A) Gemma 4 E2B Engine Build
ZIG ?= zig
HOST_CXX ?= clang++
HOST_CXXFLAGS := -std=c++17 -O3 -Wall -Wextra -Isrc -pthread
# Strict IEEE-754 reference flags (no fast-math, no FP contraction)
REF_FLAGS := -fno-fast-math -ffp-contract=off
TARGET_CXX := $(ZIG) c++ -target aarch64-linux-musl -mcpu=cortex_a53
TARGET_CXXFLAGS := -std=c++17 -O3 -s -Wall -Wextra -Isrc -pthread -static

BUILD_HOST := build/host
BUILD_A53 := build/a53
TMP_STAGE := /tmp/e2b_a53_stage
MINICPM5_STAGE := /tmp/minicpm5_a53_stage

COMMON_SRCS := src/e2b/model_view.cpp src/e2b/text.cpp
ENGINE_SRCS := $(COMMON_SRCS) src/e2b/session.cpp src/e2b/assistant.cpp src/e2b/vision.cpp src/e2b/forward.cpp src/kernels/neon/neon_kernels.cpp
LIB_SRCS := $(ENGINE_SRCS) src/e2b/c_api.cpp

MINICPM5_HDRS := src/cpu/thread_pool.hpp src/kernels/scalar/minicpm5_quant.hpp src/kernels/neon/minicpm5_kernels.hpp \
                 src/minicpm5/model_view.hpp src/minicpm5/text.hpp src/minicpm5/session.hpp src/minicpm5/forward.hpp src/minicpm5/c_api.h
MINICPM5_COMMON_SRCS := src/minicpm5/model_view.cpp src/minicpm5/text.cpp
MINICPM5_ENGINE_SRCS := $(MINICPM5_COMMON_SRCS) src/minicpm5/session.cpp src/minicpm5/forward.cpp src/kernels/neon/minicpm5_kernels.cpp
MINICPM5_LIB_SRCS := $(MINICPM5_ENGINE_SRCS) src/minicpm5/c_api.cpp

.PHONY: all host a53 minicpm5 minicpm5-host minicpm5-a53 clean

all: host a53

minicpm5: minicpm5-host minicpm5-a53

$(BUILD_HOST) $(BUILD_A53):
	mkdir -p $@

host: $(BUILD_HOST)/mem_bw $(BUILD_HOST)/e2b_inspect $(BUILD_HOST)/e2b_cli $(BUILD_HOST)/e2b_eval $(BUILD_HOST)/libe2b.a

a53: $(BUILD_A53)/mem_bw $(BUILD_A53)/e2b_inspect $(BUILD_A53)/e2b_cli $(BUILD_A53)/libe2b.a

minicpm5-host: $(BUILD_HOST)/minicpm5_inspect $(BUILD_HOST)/minicpm5_cli $(BUILD_HOST)/libminicpm5.a

minicpm5-a53: $(BUILD_A53)/minicpm5_inspect $(BUILD_A53)/minicpm5_cli $(BUILD_A53)/libminicpm5.a

$(BUILD_HOST)/mem_bw: bench/mem_bw.cpp | $(BUILD_HOST)
	$(HOST_CXX) $(HOST_CXXFLAGS) $< -o $@

$(BUILD_A53)/mem_bw: bench/mem_bw.cpp | $(BUILD_A53)
	mkdir -p $(TMP_STAGE) && $(TARGET_CXX) $(TARGET_CXXFLAGS) $< -o $(TMP_STAGE)/mem_bw && cp $(TMP_STAGE)/mem_bw $@

$(BUILD_HOST)/e2b_inspect: app/e2b_inspect.cpp $(COMMON_SRCS) | $(BUILD_HOST)
	$(HOST_CXX) $(HOST_CXXFLAGS) $(REF_FLAGS) $^ -o $@

$(BUILD_A53)/e2b_inspect: app/e2b_inspect.cpp $(COMMON_SRCS) | $(BUILD_A53)
	mkdir -p $(TMP_STAGE) && $(TARGET_CXX) $(TARGET_CXXFLAGS) $(REF_FLAGS) $^ -o $(TMP_STAGE)/e2b_inspect && cp $(TMP_STAGE)/e2b_inspect $@

$(BUILD_HOST)/e2b_cli: app/e2b_cli.cpp $(ENGINE_SRCS) | $(BUILD_HOST)
	$(HOST_CXX) $(HOST_CXXFLAGS) $(REF_FLAGS) $^ -o $@

$(BUILD_A53)/e2b_cli: app/e2b_cli.cpp $(ENGINE_SRCS) | $(BUILD_A53)
	mkdir -p $(TMP_STAGE) && $(TARGET_CXX) $(TARGET_CXXFLAGS) $(REF_FLAGS) $^ -o $(TMP_STAGE)/e2b_cli && cp $(TMP_STAGE)/e2b_cli $@

$(BUILD_HOST)/e2b_eval: app/e2b_eval.cpp $(ENGINE_SRCS) | $(BUILD_HOST)
	$(HOST_CXX) $(HOST_CXXFLAGS) $(REF_FLAGS) $^ -o $@

$(BUILD_HOST)/libe2b.a: $(LIB_SRCS) | $(BUILD_HOST)
	mkdir -p $(TMP_STAGE)/obj_host
	for f in $(LIB_SRCS); do $(HOST_CXX) $(HOST_CXXFLAGS) $(REF_FLAGS) -c $$f -o $(TMP_STAGE)/obj_host/$$(basename $$f .cpp).o; done
	ar rcs $@ $(TMP_STAGE)/obj_host/*.o

$(BUILD_A53)/libe2b.a: $(LIB_SRCS) | $(BUILD_A53)
	mkdir -p $(TMP_STAGE)/obj_a53
	for f in $(LIB_SRCS); do $(TARGET_CXX) -std=c++17 -O3 -Wall -Wextra -Isrc -pthread $(REF_FLAGS) -c $$f -o $(TMP_STAGE)/obj_a53/$$(basename $$f .cpp).o; done
	$(ZIG) ar rcs $(TMP_STAGE)/libe2b.a $(TMP_STAGE)/obj_a53/*.o && cp $(TMP_STAGE)/libe2b.a $@

$(BUILD_HOST)/minicpm5_inspect: app/minicpm5_inspect.cpp $(MINICPM5_COMMON_SRCS) $(MINICPM5_HDRS) | $(BUILD_HOST)
	$(HOST_CXX) $(HOST_CXXFLAGS) $(REF_FLAGS) app/minicpm5_inspect.cpp $(MINICPM5_COMMON_SRCS) -o $@

$(BUILD_A53)/minicpm5_inspect: app/minicpm5_inspect.cpp $(MINICPM5_COMMON_SRCS) $(MINICPM5_HDRS) | $(BUILD_A53)
	mkdir -p $(MINICPM5_STAGE) && $(TARGET_CXX) $(TARGET_CXXFLAGS) $(REF_FLAGS) app/minicpm5_inspect.cpp $(MINICPM5_COMMON_SRCS) -o $(MINICPM5_STAGE)/minicpm5_inspect && cp $(MINICPM5_STAGE)/minicpm5_inspect $@

$(BUILD_HOST)/minicpm5_cli: app/minicpm5_cli.cpp $(MINICPM5_ENGINE_SRCS) $(MINICPM5_HDRS) | $(BUILD_HOST)
	$(HOST_CXX) $(HOST_CXXFLAGS) $(REF_FLAGS) app/minicpm5_cli.cpp $(MINICPM5_ENGINE_SRCS) -o $@

$(BUILD_A53)/minicpm5_cli: app/minicpm5_cli.cpp $(MINICPM5_ENGINE_SRCS) $(MINICPM5_HDRS) | $(BUILD_A53)
	mkdir -p $(MINICPM5_STAGE) && $(TARGET_CXX) $(TARGET_CXXFLAGS) $(REF_FLAGS) app/minicpm5_cli.cpp $(MINICPM5_ENGINE_SRCS) -o $(MINICPM5_STAGE)/minicpm5_cli && cp $(MINICPM5_STAGE)/minicpm5_cli $@

$(BUILD_HOST)/libminicpm5.a: $(MINICPM5_LIB_SRCS) $(MINICPM5_HDRS) | $(BUILD_HOST)
	mkdir -p $(MINICPM5_STAGE)/obj_host
	rm -f $(MINICPM5_STAGE)/obj_host/*.o
	for f in $(MINICPM5_LIB_SRCS); do $(HOST_CXX) $(HOST_CXXFLAGS) $(REF_FLAGS) -c $$f -o $(MINICPM5_STAGE)/obj_host/$$(basename $$f .cpp).o; done
	ar rcs $@ $(MINICPM5_STAGE)/obj_host/*.o

$(BUILD_A53)/libminicpm5.a: $(MINICPM5_LIB_SRCS) $(MINICPM5_HDRS) | $(BUILD_A53)
	mkdir -p $(MINICPM5_STAGE)/obj_a53
	rm -f $(MINICPM5_STAGE)/obj_a53/*.o
	for f in $(MINICPM5_LIB_SRCS); do $(TARGET_CXX) -std=c++17 -O3 -Wall -Wextra -Isrc -pthread $(REF_FLAGS) -c $$f -o $(MINICPM5_STAGE)/obj_a53/$$(basename $$f .cpp).o; done
	$(ZIG) ar rcs $(MINICPM5_STAGE)/libminicpm5.a $(MINICPM5_STAGE)/obj_a53/*.o && cp $(MINICPM5_STAGE)/libminicpm5.a $@

$(BUILD_HOST)/test_minicpm5: tests/minicpm5/test_minicpm5.cpp $(BUILD_HOST)/libminicpm5.a | $(BUILD_HOST)
	$(HOST_CXX) $(HOST_CXXFLAGS) $(REF_FLAGS) tests/minicpm5/test_minicpm5.cpp $(BUILD_HOST)/libminicpm5.a -o $@

$(BUILD_HOST)/v4_check: docs/experiments/v4-check.cpp $(BUILD_HOST)/libminicpm5.a | $(BUILD_HOST)
	$(HOST_CXX) $(HOST_CXXFLAGS) $(REF_FLAGS) docs/experiments/v4-check.cpp $(BUILD_HOST)/libminicpm5.a -o $@

$(BUILD_HOST)/test_minicpm5_c_api: tests/minicpm5/test_c_api.c $(BUILD_HOST)/libminicpm5.a | $(BUILD_HOST)
	clang -std=c11 -O2 -Wall -Wextra -Isrc tests/minicpm5/test_c_api.c $(BUILD_HOST)/libminicpm5.a -lc++ -pthread -lm -o $@

.PHONY: test-minicpm5
test-minicpm5: $(BUILD_HOST)/test_minicpm5 $(BUILD_HOST)/v4_check $(BUILD_HOST)/test_minicpm5_c_api
	@if [ -z "$(MODEL)" ]; then \
		echo "Built host tests. Run with: make test-minicpm5 MODEL=/path/to/MiniCPM5-2B-Q4_K_M.gguf"; \
	else \
		$(BUILD_HOST)/v4_check "$(MODEL)" && \
		$(BUILD_HOST)/test_minicpm5 "$(MODEL)" && \
		$(BUILD_HOST)/test_minicpm5_c_api "$(MODEL)"; \
	fi

clean:
	rm -rf build
