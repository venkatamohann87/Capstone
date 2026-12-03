// Copyright 2026 GPU Specialization Capstone Author
// Licensed under the MIT License.

#include "image_kernels.cuh"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace gpu_pipeline {

namespace {

constexpr int kTileWidth = 16;
constexpr int kTileHeight = 16;
constexpr int kHaloRadius = 1;
constexpr int kSharedWidth = kTileWidth + 2 * kHaloRadius;
constexpr int kSharedHeight = kTileHeight + 2 * kHaloRadius;

__device__ __forceinline__ uint8_t ClampToUint8(float val) {
  return static_cast<uint8_t>(fminf(fmaxf(val, 0.0f), 255.0f));
}

// Shared-memory tiled 3x3 convolution kernel for RGB/Grayscale images.
__global__ void TiledConvolution3x3Kernel(
    const uint8_t* __restrict__ input,
    uint8_t* __restrict__ output,
    int width,
    int height,
    int channels,
    const float* __restrict__ kernel_weights,
    bool compute_sobel_magnitude) {
  __shared__ float shared_tile[kSharedHeight][kSharedWidth][3];

  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int out_x = blockIdx.x * kTileWidth + tx;
  const int out_y = blockIdx.y * kTileHeight + ty;

  // Collaborative loading of tile + 1-pixel halo into shared memory.
  for (int dy = ty; dy < kSharedHeight; dy += kTileHeight) {
    for (int dx = tx; dx < kSharedWidth; dx += kTileWidth) {
      int img_x = min(max(blockIdx.x * kTileWidth + dx - kHaloRadius, 0), width - 1);
      int img_y = min(max(blockIdx.y * kTileHeight + dy - kHaloRadius, 0), height - 1);
      int idx = (img_y * width + img_x) * channels;
      for (int c = 0; c < channels; ++c) {
        shared_tile[dy][dx][c] = static_cast<float>(input[idx + c]);
      }
    }
  }

  __syncthreads();

  if (out_x >= width || out_y >= height) {
    return;
  }

  const int out_idx = (out_y * width + out_x) * channels;

  if (compute_sobel_magnitude) {
    // Sobel X and Y kernels
    const float gx_weights[9] = {-1.0f, 0.0f, 1.0f,
                                 -2.0f, 0.0f, 2.0f,
                                 -1.0f, 0.0f, 1.0f};
    const float gy_weights[9] = {-1.0f, -2.0f, -1.0f,
                                  0.0f,  0.0f,  0.0f,
                                  1.0f,  2.0f,  1.0f};
    for (int c = 0; c < channels; ++c) {
      float sum_x = 0.0f;
      float sum_y = 0.0f;
      int k_idx = 0;
      for (int ky = 0; ky < 3; ++ky) {
        for (int kx = 0; kx < 3; ++kx) {
          float pixel = shared_tile[ty + ky][tx + kx][c];
          sum_x += pixel * gx_weights[k_idx];
          sum_y += pixel * gy_weights[k_idx];
          ++k_idx;
        }
      }
      float mag = sqrtf(sum_x * sum_x + sum_y * sum_y);
      output[out_idx + c] = ClampToUint8(mag);
    }
  } else {
    for (int c = 0; c < channels; ++c) {
      float sum = 0.0f;
      int k_idx = 0;
      for (int ky = 0; ky < 3; ++ky) {
        for (int kx = 0; kx < 3; ++kx) {
          sum += shared_tile[ty + ky][tx + kx][c] * kernel_weights[k_idx];
          ++k_idx;
        }
      }
      output[out_idx + c] = ClampToUint8(sum);
    }
  }
}

// Pointwise grayscale conversion + inversion kernel.
__global__ void GrayscaleInvertKernel(
    const uint8_t* __restrict__ input,
    uint8_t* __restrict__ output,
    int width,
    int height,
    int channels) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) {
    return;
  }

  const int idx = (y * width + x) * channels;
  if (channels >= 3) {
    float lum = 0.299f * input[idx] + 0.587f * input[idx + 1] + 0.114f * input[idx + 2];
    uint8_t inv = ClampToUint8(255.0f - lum);
    output[idx] = inv;
    output[idx + 1] = inv;
    output[idx + 2] = inv;
  } else {
    output[idx] = static_cast<uint8_t>(255 - input[idx]);
  }
}

}  // namespace

cudaError_t LaunchImageFilterKernel(
    const uint8_t* d_input,
    uint8_t* d_output,
    int width,
    int height,
    int channels,
    FilterType filter_type,
    cudaStream_t stream) {
  dim3 block_dim(kTileWidth, kTileHeight);
  dim3 grid_dim((width + kTileWidth - 1) / kTileWidth,
                (height + kTileHeight - 1) / kTileHeight);

  if (filter_type == FilterType::kGrayscaleInvert) {
    GrayscaleInvertKernel<<<grid_dim, block_dim, 0, stream>>>(
        d_input, d_output, width, height, channels);
    return cudaGetLastError();
  }

  float h_weights[9] = {0.0f};
  bool is_sobel = false;

  switch (filter_type) {
    case FilterType::kGaussianBlur: {
      const float gauss[9] = {1.0f / 16.0f, 2.0f / 16.0f, 1.0f / 16.0f,
                              2.0f / 16.0f, 4.0f / 16.0f, 2.0f / 16.0f,
                              1.0f / 16.0f, 2.0f / 16.0f, 1.0f / 16.0f};
      std::memcpy(h_weights, gauss, sizeof(h_weights));
      break;
    }
    case FilterType::kSharpen: {
      const float sharp[9] = {0.0f, -1.0f,  0.0f,
                             -1.0f,  5.0f, -1.0f,
                              0.0f, -1.0f,  0.0f};
      std::memcpy(h_weights, sharp, sizeof(h_weights));
      break;
    }
    case FilterType::kSobelEdge:
      is_sobel = true;
      break;
    default:
      break;
  }

  float* d_weights = nullptr;
  cudaError_t err = cudaMalloc(&d_weights, sizeof(h_weights));
  if (err != cudaSuccess) {
    return err;
  }

  err = cudaMemcpyAsync(d_weights, h_weights, sizeof(h_weights),
                        cudaMemcpyHostToDevice, stream);
  if (err != cudaSuccess) {
    cudaFree(d_weights);
    return err;
  }

  TiledConvolution3x3Kernel<<<grid_dim, block_dim, 0, stream>>>(
      d_input, d_output, width, height, channels, d_weights, is_sobel);

  err = cudaGetLastError();
  cudaStreamSynchronize(stream);
  cudaFree(d_weights);
  return err;
}

void ApplyCpuReferenceFilter(
    const uint8_t* h_input,
    uint8_t* h_output,
    int width,
    int height,
    int channels,
    FilterType filter_type) {
  auto clamp_u8 = [](float v) -> uint8_t {
    return static_cast<uint8_t>(std::min(std::max(v, 0.0f), 255.0f));
  };

  if (filter_type == FilterType::kGrayscaleInvert) {
    for (int i = 0; i < width * height; ++i) {
      int idx = i * channels;
      if (channels >= 3) {
        float lum = 0.299f * h_input[idx] + 0.587f * h_input[idx + 1] +
                    0.114f * h_input[idx + 2];
        uint8_t inv = clamp_u8(255.0f - lum);
        h_output[idx] = inv;
        h_output[idx + 1] = inv;
        h_output[idx + 2] = inv;
      } else {
        h_output[idx] = static_cast<uint8_t>(255 - h_input[idx]);
      }
    }
    return;
  }

  const float gauss[9] = {1.0f / 16.0f, 2.0f / 16.0f, 1.0f / 16.0f,
                          2.0f / 16.0f, 4.0f / 16.0f, 2.0f / 16.0f,
                          1.0f / 16.0f, 2.0f / 16.0f, 1.0f / 16.0f};
  const float sharp[9] = {0.0f, -1.0f,  0.0f,
                         -1.0f,  5.0f, -1.0f,
                          0.0f, -1.0f,  0.0f};
  const float gx[9] = {-1.0f, 0.0f, 1.0f, -2.0f, 0.0f, 2.0f, -1.0f, 0.0f, 1.0f};
  const float gy[9] = {-1.0f, -2.0f, -1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 2.0f, 1.0f};

  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      int out_idx = (y * width + x) * channels;
      for (int c = 0; c < channels; ++c) {
        if (filter_type == FilterType::kSobelEdge) {
          float sx = 0.0f;
          float sy = 0.0f;
          int k = 0;
          for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
              int ix = std::min(std::max(x + dx, 0), width - 1);
              int iy = std::min(std::max(y + dy, 0), height - 1);
              float val = static_cast<float>(h_input[(iy * width + ix) * channels + c]);
              sx += val * gx[k];
              sy += val * gy[k];
              ++k;
            }
          }
          h_output[out_idx + c] = clamp_u8(std::sqrt(sx * sx + sy * sy));
        } else {
          const float* w = (filter_type == FilterType::kGaussianBlur) ? gauss : sharp;
          float sum = 0.0f;
          int k = 0;
          for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
              int ix = std::min(std::max(x + dx, 0), width - 1);
              int iy = std::min(std::max(y + dy, 0), height - 1);
              float val = static_cast<float>(h_input[(iy * width + ix) * channels + c]);
              sum += val * w[k];
              ++k;
            }
          }
          h_output[out_idx + c] = clamp_u8(sum);
        }
      }
    }
  }
}

}  // namespace gpu_pipeline
