#!/usr/bin/env bash
# End-to-end build, dataset preparation, execution, and artifact export script.
set -euo pipefail

echo "=== [1/4] Building CUDA Batch Image Pipeline ==="
make clean && make all

echo "=== [2/4] Ensuring Input Dataset Exists ==="
mkdir -p data/input data/output logs
if [ -z "$(ls -A data/input/*.ppm 2>/dev/null)" ]; then
  echo "Generating synthetic high-resolution test images (1024x1024 to 4096x2160)..."
  python3 scripts/generate_test_images.py --output-dir data/input
fi

echo "=== [3/4] Running GPU Batch Processing Across Filters ==="
./bin/gpu_image_pipeline --input-dir data/input --output-dir data/output --filter sobel --streams 4 --csv-log logs/sobel_benchmark.csv | tee logs/execution_output.log
./bin/gpu_image_pipeline --input-dir data/input --output-dir data/output --filter gaussian --streams 4 --csv-log logs/gaussian_benchmark.csv | tee -a logs/execution_output.log
./bin/gpu_image_pipeline --input-dir data/input --output-dir data/output --filter sharpen --streams 4 --csv-log logs/sharpen_benchmark.csv | tee -a logs/execution_output.log

echo "=== [4/4] Converting Output PPM Artifacts to PNG for Easy Viewing ==="
python3 scripts/ppm_to_png.py --input-dir data/output --output-dir data/output

echo "All done! Check data/output/ and logs/ for execution artifacts."
