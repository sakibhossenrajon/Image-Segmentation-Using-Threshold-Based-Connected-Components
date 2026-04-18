"""
ACMSE 26 Programming Contest
Authors: Sakib, Aashish, Aadarsh
"""

import os
import sys
import time
import argparse
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))
from fast_segment import segment_image, load_image, save_mask, THRESHOLD


def run_all(input_dir: str, output_dir: str) -> None:
    """Segment all PNG images in input_dir and write masks to output_dir."""
    os.makedirs(output_dir, exist_ok=True)

    files = sorted([f for f in os.listdir(input_dir)
                    if f.lower().endswith('.png') and not f.startswith('._')])
    if not files:
        print(f"No PNG images found in: {input_dir}")
        return

    print(f"\n{'='*60}")
    print(f"  Segmenting {len(files)} images  (threshold={THRESHOLD})")
    print(f"  Input:  {input_dir}/")
    print(f"  Output: {output_dir}/")
    print(f"{'='*60}")

    t_total = time.perf_counter()
    for fname in files:
        t0 = time.perf_counter()
        img    = load_image(os.path.join(input_dir, fname))
        labels = segment_image(img)
        save_mask(labels, os.path.join(output_dir, fname))
        elapsed = time.perf_counter() - t0
        print(f"  {fname:22s} | {img.shape[0]:3d}x{img.shape[1]:<3d} "
              f"| {labels.max()+1:5d} segs | {elapsed*1000:.0f}ms")

    total = time.perf_counter() - t_total
    n = len(files)
    print(f"\n  Done! {n} images in {total:.2f}s  ({total/n*1000:.0f}ms/img)")
    print(f"  Submit the '{output_dir}/' folder")
    print(f"{'='*60}\n")


def evaluate(train_img_dir: str) -> None:

    files = sorted([f for f in os.listdir(train_img_dir)
                    if f.lower().endswith('.png') and not f.startswith('._')])

    print(f"\n{'='*65}")
    print(f"  ACMSE 2026 Verification | threshold={THRESHOLD} | {len(files)} images")
    print(f"{'='*65}")
    print(f"  {'file':22s} {'segs':>5} {'violations':>12} {'ms':>5}")
    print(f"  {'-'*50}")

    total_violations = 0
    t_start = time.perf_counter()

    for fname in files:
        img    = load_image(os.path.join(train_img_dir, fname)).astype(np.int32)
        labels = segment_image(img)

        dh = np.abs(img[:, :-1] - img[:, 1:])
        dv = np.abs(img[:-1, :] - img[1:, :])
        sv = int(np.sum((dh <= THRESHOLD) & (labels[:, :-1] != labels[:, 1:])))
        sv += int(np.sum((dv <= THRESHOLD) & (labels[:-1, :] != labels[1:, :])))
        total_violations += sv

        status = "OK" if sv == 0 else f"FAIL sv={sv}"
        print(f"  {fname:22s} {labels.max()+1:>5} {status:>12}")

    elapsed = time.perf_counter() - t_start
    print(f"\n  Total violations : {total_violations}  (must be 0)")
    print(f"  Time             : {elapsed:.2f}s  ({elapsed/len(files)*1000:.0f}ms/img)")
    result = "PASSED" if total_violations == 0 else "FAILED"
    print(f"  Result           : {result}")
    print(f"{'='*65}\n")


def main():
    parser = argparse.ArgumentParser(
        description='ACMSE 2026 - threshold=15 connected-component segmentation')
    parser.add_argument('--input',        default='test/images')
    parser.add_argument('--output',       default='outputs')
    parser.add_argument('--verify',       action='store_true',
                        help='Verify rule correctness on train set before running')
    parser.add_argument('--train_images', default='train/images')
    parser.add_argument('--train_masks',  default='train/masks')
    args = parser.parse_args()

    if args.verify:
        evaluate(args.train_images)

    run_all(args.input, args.output)


if __name__ == '__main__':
    main()
