#!/usr/bin/env python3
import argparse
import glob
import os
from PIL import Image

def convert_all(input_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    for ppm_path in sorted(glob.glob(os.path.join(input_dir, "*.ppm"))):
        base = os.path.splitext(os.path.basename(ppm_path))[0]
        png_path = os.path.join(output_dir, f"{base}.png")
        with Image.open(ppm_path) as img:
            img.save(png_path, format="PNG")
        print(f"Converted {ppm_path} -> {png_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", default="data/output")
    parser.add_argument("--output-dir", default="data/output")
    args = parser.parse_args()
    convert_all(args.input_dir, args.output_dir)
