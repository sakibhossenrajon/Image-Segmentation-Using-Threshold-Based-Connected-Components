"""
ACMSE 2026 - Train Verification Script
Authors: Sakib, Aashish, Aadarsh
"""
import os
import sys
import time
import argparse
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))
from fast_segment import segment_image, load_image, THRESHOLD

def check_violations(labels: np.ndarray, img: np.ndarray) -> tuple[int, int]:
    img_i = img.astype(np.int32)
    dh = np.abs(img_i[:, :-1] - img_i[:, 1:])
    dv = np.abs(img_i[:-1, :] - img_i[1:, :])
    split = (int(np.sum((dh <= THRESHOLD) & (labels[:, :-1] != labels[:, 1:])))
           + int(np.sum((dv <= THRESHOLD) & (labels[:-1, :] != labels[1:, :]))))
    merge_note = (int(np.sum((dh > THRESHOLD) & (labels[:, :-1] == labels[:, 1:])))
                + int(np.sum((dv > THRESHOLD) & (labels[:-1, :] == labels[1:, :]))))
    return split, merge_note

def evaluate(train_img_dir: str) -> None:
    files = sorted([f for f in os.listdir(train_img_dir)
                    if f.lower().endswith('.png') and not f.startswith('._')])
    print(f"\n{'='*70}")
    print(f" ACMSE 2026 - Rule Verification | threshold={THRESHOLD}")
    print(f" {len(files)} train images")
    print(f"{'='*70}")
    print(f" {'file':22s} {'segs':>8} {'split_v':>10} {'note':>40}")
    print(f" {'-'*75}")
    total_split = 0
    t_start = time.perf_counter()
    for fname in files:
        img = load_image(os.path.join(train_img_dir, fname))
        labels = segment_image(img)
        sv, mn = check_violations(labels, img)
        total_split += sv
        note = f"(high-diff same-seg pairs: {mn})"
        status = "CORRECT" if sv == 0 else f"WRONG (sv={sv})"
        print(f" {fname:22s} {labels.max()+1:>8} {sv:>10} {note}")
    elapsed = time.perf_counter() - t_start
    print(f"\n{'='*70}")
    print(f" Total split violations : {total_split} (must be 0)")
    print(f" Time : {elapsed:.2f}s ({elapsed/len(files)*1000:.0f}ms/img)")
    print(f" Verdict : {'ALL CORRECT' if total_split == 0 else 'ERRORS FOUND'}")
    print(f"\n NOTE: High-diff same-seg pairs are allowed due to transitive connectivity.")
    print(f"{'='*70}\n")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train_images', default='train/images')
    args = parser.parse_args()
    evaluate(args.train_images)

if __name__ == '__main__':
    main()