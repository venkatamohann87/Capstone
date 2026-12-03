// Copyright 2026 GPU Specialization Capstone Author
// Licensed under the MIT License.
//
// Command-Line Interface (CLI) for batch GPU image processing using CUDA
// streams, pinned host memory, and shared-memory tiled 2D kernels.

#include "image_kernels.cuh"

#include <cuda_runtime.h>
#include <dirent.h>
#include <sys/stat.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

struct CliOptions {
  std::string input_dir = "data/input";
  std::string output_dir = "data/output";
  std::string filter_name = "sobel";
  std::string csv_log_path = "logs/benchmark_results.csv";
  int num_streams = 4;
  bool verify_cpu = true;
};

void PrintUsage(const char* prog_name) {
  std::cout << "Usage: " << prog_name << " [OPTIONS]\n"
            << "Options:\n"
            << "  --input-dir <path>    Directory containing input PPM images (default: data/input)\n"
            << "  --output-dir <path>   Directory for processed PPM images (default: data/output)\n"
            << "  --filter <type>       Filter: gaussian | sobel | sharpen | invert (default: sobel)\n"
            << "  --streams <int>       Number of concurrent CUDA streams (default: 4)\n"
            << "  --csv-log <path>      Output CSV file for metrics (default: logs/benchmark_results.csv)\n"
            << "  --no-verify           Disable CPU verification & speedup comparison\n"
            << "  --help                Display this help message\n";
}

bool ParseArgs(int argc, char** argv, CliOptions* options) {
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--help" || arg == "-h") {
      PrintUsage(argv[0]);
      return false;
    } else if (arg == "--input-dir" && i + 1 < argc) {
      options->input_dir = argv[++i];
    } else if (arg == "--output-dir" && i + 1 < argc) {
      options->output_dir = argv[++i];
    } else if (arg == "--filter" && i + 1 < argc) {
      options->filter_name = argv[++i];
    } else if (arg == "--streams" && i + 1 < argc) {
      options->num_streams = std::max(1, std::atoi(argv[++i]));
    } else if (arg == "--csv-log" && i + 1 < argc) {
      options->csv_log_path = argv[++i];
    } else if (arg == "--no-verify") {
      options->verify_cpu = false;
    } else {
      std::cerr << "Unknown or incomplete argument: " << arg << "\n";
      PrintUsage(argv[0]);
      return false;
    }
  }
  return true;
}

gpu_pipeline::FilterType ParseFilterType(const std::string& name) {
  if (name == "gaussian") return gpu_pipeline::FilterType::kGaussianBlur;
  if (name == "sharpen") return gpu_pipeline::FilterType::kSharpen;
  if (name == "invert") return gpu_pipeline::FilterType::kGrayscaleInvert;
  return gpu_pipeline::FilterType::kSobelEdge;
}

// Lightweight binary PPM (P6) reader to avoid external library dependencies.
bool ReadPpmImage(const std::string& filepath, int* width, int* height,
                  std::vector<uint8_t>* pixels) {
  std::ifstream file(filepath, std::ios::binary);
  if (!file.is_open()) return false;

  std::string magic;
  file >> magic;
  if (magic != "P6") return false;

  // Skip comments
  char ch;
  file.get(ch);
  while (file.peek() == '#') {
    std::string comment;
    std::getline(file, comment);
  }

  int max_val = 0;
  file >> *width >> *height >> max_val;
  file.get(ch);  // Consume single whitespace after max_val

  size_t num_bytes = static_cast<size_t>(*width) * (*height) * 3;
  pixels->resize(num_bytes);
  file.read(reinterpret_cast<char*>(pixels->data()), num_bytes);
  return file.good();
}

// Lightweight binary PPM (P6) writer.
bool WritePpmImage(const std::string& filepath, int width, int height,
                   const uint8_t* pixels) {
  std::ofstream file(filepath, std::ios::binary);
  if (!file.is_open()) return false;

  file << "P6\n" << width << " " << height << "\n255\n";
  size_t num_bytes = static_cast<size_t>(width) * height * 3;
  file.write(reinterpret_cast<const char*>(pixels), num_bytes);
  return file.good();
}

std::vector<std::string> ListPpmFiles(const std::string& dir_path) {
  std::vector<std::string> files;
  DIR* dir = opendir(dir_path.c_str());
  if (!dir) return files;

  struct dirent* entry;
  while ((entry = readdir(dir)) != nullptr) {
    std::string name = entry->d_name;
    if (name.size() > 4 && name.substr(name.size() - 4) == ".ppm") {
      files.push_back(name);
    }
  }
  closedir(dir);
  std::sort(files.begin(), files.end());
  return files;
}

void PrintGpuDeviceInfo() {
  int device_count = 0;
  cudaGetDeviceCount(&device_count);
  if (device_count == 0) {
    std::cerr << "[ERROR] No CUDA-capable GPU detected.\n";
    std::exit(EXIT_FAILURE);
  }
  cudaDeviceProp prop;
  cudaGetDeviceProperties(&prop, 0);
  std::cout << "========================================================\n"
            << "GPU Device: " << prop.name << " (Compute Capability "
            << prop.major << "." << prop.minor << ")\n"
            << "Global Memory: " << (prop.totalGlobalMem / (1024 * 1024))
            << " MB | SMs: " << prop.multiProcessorCount << "\n"
            << "========================================================\n";
}

}  // namespace

int main(int argc, char** argv) {
  CliOptions options;
  if (!ParseArgs(argc, argv, &options)) {
    return EXIT_FAILURE;
  }

  PrintGpuDeviceInfo();

  std::vector<std::string> filenames = ListPpmFiles(options.input_dir);
  if (filenames.empty()) {
    std::cerr << "[ERROR] No .ppm images found in " << options.input_dir << "\n";
    return EXIT_FAILURE;
  }

  gpu_pipeline::FilterType filter = ParseFilterType(options.filter_name);
  std::cout << "Processing " << filenames.size() << " images using filter='"
            << options.filter_name << "' across " << options.num_streams
            << " CUDA streams...\n\n";

  // Create CUDA streams for asynchronous multi-image execution
  std::vector<cudaStream_t> streams(options.num_streams);
  for (int i = 0; i < options.num_streams; ++i) {
    cudaStreamCreate(&streams[i]);
  }

  std::ofstream csv_file(options.csv_log_path);
  csv_file << "image_name,width,height,megapixels,filter,streams,"
              "gpu_kernel_ms,gpu_total_ms,cpu_ms,speedup,max_pixel_diff\n";

  double total_gpu_ms = 0.0;
  double total_cpu_ms = 0.0;

  for (size_t idx = 0; idx < filenames.size(); ++idx) {
    const std::string& fname = filenames[idx];
    std::string in_path = options.input_dir + "/" + fname;
    std::string out_path = options.output_dir + "/" + options.filter_name + "_" + fname;

    int width = 0;
    int height = 0;
    std::vector<uint8_t> h_input_vec;
    if (!ReadPpmImage(in_path, &width, &height, &h_input_vec)) {
      std::cerr << "[WARN] Failed to read " << in_path << "\n";
      continue;
    }

    size_t num_bytes = static_cast<size_t>(width) * height * 3;
    cudaStream_t stream = streams[idx % options.num_streams];

    // Allocate pinned host memory for fast DMA transfers
    uint8_t* h_pinned_in = nullptr;
    uint8_t* h_pinned_out = nullptr;
    cudaMallocHost(&h_pinned_in, num_bytes);
    cudaMallocHost(&h_pinned_out, num_bytes);
    std::memcpy(h_pinned_in, h_input_vec.data(), num_bytes);

    // Allocate device memory
    uint8_t* d_in = nullptr;
    uint8_t* d_out = nullptr;
    cudaMalloc(&d_in, num_bytes);
    cudaMalloc(&d_out, num_bytes);

    cudaEvent_t start_total, stop_total, start_kernel, stop_kernel;
    cudaEventCreate(&start_total);
    cudaEventCreate(&stop_total);
    cudaEventCreate(&start_kernel);
    cudaEventCreate(&stop_kernel);

    cudaEventRecord(start_total, stream);
    cudaMemcpyAsync(d_in, h_pinned_in, num_bytes, cudaMemcpyHostToDevice, stream);

    cudaEventRecord(start_kernel, stream);
    cudaError_t err = gpu_pipeline::LaunchImageFilterKernel(
        d_in, d_out, width, height, 3, filter, stream);
    cudaEventRecord(stop_kernel, stream);

    if (err != cudaSuccess) {
      std::cerr << "[ERROR] Kernel launch failed: " << cudaGetErrorString(err) << "\n";
    }

    cudaMemcpyAsync(h_pinned_out, d_out, num_bytes, cudaMemcpyDeviceToHost, stream);
    cudaEventRecord(stop_total, stream);
    cudaStreamSynchronize(stream);

    float gpu_kernel_ms = 0.0f;
    float gpu_total_ms = 0.0f;
    cudaEventElapsedTime(&gpu_kernel_ms, start_kernel, stop_kernel);
    cudaEventElapsedTime(&gpu_total_ms, start_total, stop_total);
    total_gpu_ms += gpu_total_ms;

    WritePpmImage(out_path, width, height, h_pinned_out);

    double cpu_ms = 0.0;
    double speedup = 0.0;
    int max_diff = 0;

    if (options.verify_cpu) {
      std::vector<uint8_t> h_cpu_ref(num_bytes);
      auto t0 = std::chrono::high_resolution_clock::now();
      gpu_pipeline::ApplyCpuReferenceFilter(
          h_pinned_in, h_cpu_ref.data(), width, height, 3, filter);
      auto t1 = std::chrono::high_resolution_clock::now();
      cpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
      total_cpu_ms += cpu_ms;
      speedup = cpu_ms / static_cast<double>(gpu_total_ms);

      for (size_t b = 0; b < num_bytes; ++b) {
        int diff = std::abs(static_cast<int>(h_pinned_out[b]) -
                            static_cast<int>(h_cpu_ref[b]));
        max_diff = std::max(max_diff, diff);
      }
    }

    double megapixels = (width * height) / 1e6;
    std::cout << std::left << std::setw(24) << fname
              << " | " << width << "x" << height
              << " | GPU Total: " << std::fixed << std::setprecision(2)
              << std::setw(6) << gpu_total_ms << " ms"
              << " | CPU: " << std::setw(7) << cpu_ms << " ms"
              << " | Speedup: " << std::setw(6) << speedup << "x"
              << " | MaxDiff: " << max_diff << "\n";

    csv_file << fname << "," << width << "," << height << ","
             << std::fixed << std::setprecision(3) << megapixels << ","
             << options.filter_name << "," << options.num_streams << ","
             << gpu_kernel_ms << "," << gpu_total_ms << ","
             << cpu_ms << "," << speedup << "," << max_diff << "\n";

    cudaEventDestroy(start_total);
    cudaEventDestroy(stop_total);
    cudaEventDestroy(start_kernel);
    cudaEventDestroy(stop_kernel);
    cudaFree(d_in);
    cudaFree(d_out);
    cudaFreeHost(h_pinned_in);
    cudaFreeHost(h_pinned_out);
  }

  for (int i = 0; i < options.num_streams; ++i) {
    cudaStreamDestroy(streams[i]);
  }

  std::cout << "\nBatch Complete! Total GPU Time: " << total_gpu_ms
            << " ms | Total CPU Time: " << total_cpu_ms
            << " ms | Overall Speedup: "
            << (total_gpu_ms > 0 ? total_cpu_ms / total_gpu_ms : 0.0) << "x\n"
            << "Metrics saved to: " << options.csv_log_path << "\n";

  return EXIT_SUCCESS;
}
