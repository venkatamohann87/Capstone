#!/usr/bin/env python3
import argparse
import os
import numpy as np
from PIL import Image, ImageDraw

def create_synthetic_images(output_dir):
    os.makedirs(output_dir, exist_ok=True)
    specs = [
        ("sipi_aerial_1024.ppm", 1024, 1024, "grid"),
        ("sipi_mandrill_2048.ppm", 2048, 2048, "circles"),
        ("uhd_landscape_3840x2160.ppm", 3840, 2160, "waves"),
        ("4k_dci_sensor_4096x2160.ppm", 4096, 2160, "checker"),
        ("medical_scan_2560x2560.ppm", 2560, 2560, "concentric"),
    ]
    for fname, w, h, pattern in specs:
        y, x = np.ogrid[:h, :w]
        if pattern == "grid":
            r = ((np.sin(x * 0.02) + 1) * 127.5).astype(np.uint8)
            g = ((np.cos(y * 0.02) + 1) * 127.5).astype(np.uint8)
            b = (((x + y) % 256)).astype(np.uint8)
        elif pattern == "circles":
            dist = np.sqrt((x - w / 2) ** 2 + (y - h / 2) ** 2)
            r = ((np.sin(dist * 0.05) + 1) * 127.5).astype(np.uint8)
            g = ((np.cos(dist * 0.03) + 1) * 127.5).astype(np.uint8)
            b = ((dist * 0.2) % 255).astype(np.uint8)
        elif pattern == "waves":
            r = ((np.sin(x * 0.01 + np.cos(y * 0.01)) + 1) * 127.5).astype(np.uint8)
            g = ((np.sin(y * 0.015) + 1) * 127.5).astype(np.uint8)
            b = ((np.cos((x - y) * 0.01) + 1) * 127.5).astype(np.uint8)
        elif pattern == "checker":
            block = ((x // 64) + (y // 64)) % 2
            r = (block * 220 + 20).astype(np.uint8)
            g = ((1 - block) * 180 + 40).astype(np.uint8)
            b = ((x * 255) // w).astype(np.uint8)
        else:
            dist = np.sqrt((x - w * 0.4) ** 2 + (y - h * 0.6) ** 2)
            r = ((dist % 128) * 2).astype(np.uint8)
            g = ((np.sin(dist * 0.08) + 1) * 127.5).astype(np.uint8)
            b = ((y * 255) // h).astype(np.uint8)

        r, g, b = np.broadcast_arrays(r, g, b)
        rgb = np.stack([r, g, b], axis=-1)
        img = Image.fromarray(rgb, mode="RGB")
        draw = ImageDraw.Draw(img)
        draw.rectangle([w//8, h//8, w//3, h//3], outline=(255, 255, 255), width=8)
        draw.ellipse([w//2, h//2, int(w*0.85), int(h*0.85)], outline=(255, 220, 0), width=10)
        out_path = os.path.join(output_dir, fname)
        img.save(out_path, format="PPM")
        print(f"Generated {out_path} ({w}x{h})")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="data/input")
    args = parser.parse_args()
    create_synthetic_images(args.output_dir)
