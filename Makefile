# Makefile for CUDA Batch Image Processing Pipeline
# Follows Google C++ Style Guide compiler warnings and optimization flags.

NVCC ?= nvcc
CXX_STD = -std=c++17
NVCC_FLAGS = $(CXX_STD) -O3 -Iinclude -Xcompiler "-Wall -Wextra -Wpedantic"
# Target common NVIDIA architectures (Turing, Ampere, Ada, Hopper)
ARCH_FLAGS = -gencode arch=compute_75,code=sm_75 \
             -gencode arch=compute_80,code=sm_80 \
             -gencode arch=compute_86,code=sm_86 \
             -gencode arch=compute_89,code=sm_89

TARGET = bin/gpu_image_pipeline
SRCS = src/main.cu src/image_kernels.cu
OBJS = build/main.o build/image_kernels.o

.PHONY: all clean run benchmark

all: $(TARGET)

$(TARGET): $(OBJS)
	@mkdir -p bin
	$(NVCC) $(NVCC_FLAGS) $(ARCH_FLAGS) $(OBJS) -o $(TARGET)

build/%.o: src/%.cu include/image_kernels.cuh
	@mkdir -p build
	$(NVCC) $(NVCC_FLAGS) $(ARCH_FLAGS) -c $< -o $@

run: $(TARGET)
	@mkdir -p data/output logs
	./$(TARGET) --input-dir data/input --output-dir data/output --filter sobel --streams 4

benchmark: $(TARGET)
	@mkdir -p data/output logs
	./$(TARGET) --input-dir data/input --output-dir data/output --filter sobel --streams 4 --csv-log logs/sobel_benchmark.csv
	./$(TARGET) --input-dir data/input --output-dir data/output --filter gaussian --streams 4 --csv-log logs/gaussian_benchmark.csv
	./$(TARGET) --input-dir data/input --output-dir data/output --filter sharpen --streams 4 --csv-log logs/sharpen_benchmark.csv

clean:
	rm -rf build bin
