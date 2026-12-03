// Copyright 2026 GPU Specialization Capstone Author
// Licensed under the MIT License.
//
// CUDA kernel declarations and image processing pipeline definitions
// adhering to the Google C++ Style Guide.

#ifndef CUDA_BATCH_IMAGE_PIPELINE_INCLUDE_IMAGE_KERNELS_CUH_
#define CUDA_BATCH_IMAGE_PIPELINE_INCLUDE_IMAGE_KERNELS_CUH_

#include <cuda_runtime.h>
#include <cstdint>
#include <string>

namespace gpu_pipeline {

// Supported GPU image filtering operations.
enum class FilterType {
  kGaussianBlur,
  kSobelEdge,
  kSharpen,
  kGrayscaleInvert
};

// Holds metadata and device/host pointers for an image buffer.
struct ImageBuffer {
  int width = 0;
  int height = 0;
  int channels = 3;  // Default RGB
  uint8_t* data = nullptr;
};

// Launches the requested CUDA kernel on the provided device buffers.
// Uses shared-memory tiling for 2D stencil operations (Gaussian, Sobel, Sharpen).
cudaError_t LaunchImageFilterKernel(
    const uint8_t* d_input,
    uint8_t* d_output,
    int width,
    int height,
    int channels,
    FilterType filter_type,
    cudaStream_t stream = 0);

// Host-side CPU reference implementation for verification and speedup benchmarking.
void ApplyCpuReferenceFilter(
    const uint8_t* h_input,
    uint8_t* h_output,
    int width,
    int height,
    int channels,
    FilterType filter_type);

}  // namespace gpu_pipeline

#endif  // CUDA_BATCH_IMAGE_PIPELINE_INCLUDE_IMAGE_KERNELS_CUH_
