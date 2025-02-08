CXX   ?= g++
NVCC  ?= nvcc
ARCH  ?= native
BUILD := build

CXXFLAGS := -std=c++17 -march=native -mtune=native -pthread \
            -Wall -Wextra -pedantic
NVFLAGS  := -std=c++17 -arch=$(ARCH) \
            -Xcompiler -Wall,-Wextra,-march=native,-mtune=native
RUNNER   :=

ifeq ($(SAN),1)
	CXXFLAGS += -g -O0 -fsanitize=address,undefined
	NVFLAGS  += -G -g -O0
	RUNNER   := compute-sanitizer --tool memcheck --leak-check full
	BUILD    := build/san
else
	CXXFLAGS += -O3 -flto -ffast-math -fomit-frame-pointer
	NVFLAGS  += -O3 -lineinfo -use_fast_math -restrict \
	            -Xcompiler -ffast-math,-fomit-frame-pointer
endif

BINS := $(BUILD)/SRFLP $(BUILD)/PageRank $(BUILD)/AffinityPropagation

.PHONY: all run run-srflp run-pagerank run-ap clean

all: $(BINS)

$(BUILD):
	mkdir -p $@

$(BUILD)/SRFLP: tasks/SRFLP.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD)/PageRank: tasks/PageRank.cu | $(BUILD)
	$(NVCC) $(NVFLAGS) $< -o $@

$(BUILD)/AffinityPropagation: tasks/AffinityPropagation.cu | $(BUILD)
	$(NVCC) $(NVFLAGS) $< -o $@

# Programs read their input from data/ relative to the repo root.
run: run-srflp run-pagerank run-ap

run-srflp: $(BUILD)/SRFLP
	$<

run-pagerank: $(BUILD)/PageRank data/PageRank.txt
	$(RUNNER) $<

# PageRank.txt is committed xz-compressed (110 MB -> 6 MB); unpack on demand.
data/PageRank.txt: data/PageRank.txt.xz
	xz -dc $< > $@

run-ap: $(BUILD)/AffinityPropagation
	$(RUNNER) $<

clean:
	rm -rf build
