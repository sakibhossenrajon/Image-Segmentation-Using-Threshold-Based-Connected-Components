"""
ACMSE 2026 - Exact Threshold-Based Segmentation
Authors: Sakib, Aashish, Aadarsh
"""

import os
import numpy as np
from PIL import Image

THRESHOLD = 15


def segment_image(image: np.ndarray) -> np.ndarray:
    """
    Segment image by connected components where adjacent pixels satisfy |diff| <= 15.

    Parameters
    ----------
    image : np.ndarray  shape (H, W), dtype uint8 or any integer

    Returns
    -------
    labels : np.ndarray  shape (H, W), dtype int32
        Scan-order labels: 0 = segment containing top-left pixel,
        increasing by order of first appearance in raster scan.
    """
    H, W = image.shape
    img  = image.astype(np.int32)
    N    = H * W


    h_mask = np.abs(img[:, :-1] - img[:, 1:]) <= THRESHOLD
    r, c   = np.where(h_mask)
    h_a    = (r * W + c).tolist()       
    h_b    = (r * W + c + 1).tolist()   

    v_mask = np.abs(img[:-1, :] - img[1:, :]) <= THRESHOLD
    r, c   = np.where(v_mask)
    v_a    = (r * W + c).tolist()       
    v_b    = ((r + 1) * W + c).tolist()  

    parent = list(range(N))
    rank   = [0] * N              

    for a, b in zip(h_a, h_b):
        ra = a
        while parent[ra] != ra:
            ra = parent[ra]
        x = a
        while parent[x] != ra:
            parent[x], x = ra, parent[x]

        rb = b
        while parent[rb] != rb:
            rb = parent[rb]
        x = b
        while parent[x] != rb:
            parent[x], x = rb, parent[x]

        if ra != rb:
            if rank[ra] < rank[rb]:
                ra, rb = rb, ra
            parent[rb] = ra
            if rank[ra] == rank[rb]:
                rank[ra] += 1

    for a, b in zip(v_a, v_b):
        ra = a
        while parent[ra] != ra:
            ra = parent[ra]
        x = a
        while parent[x] != ra:
            parent[x], x = ra, parent[x]

        rb = b
        while parent[rb] != rb:
            rb = parent[rb]
        x = b
        while parent[x] != rb:
            parent[x], x = rb, parent[x]

        if ra != rb:
            if rank[ra] < rank[rb]:
                ra, rb = rb, ra
            parent[rb] = ra
            if rank[ra] == rank[rb]:
                rank[ra] += 1


    p = np.array(parent, dtype=np.int32)
    for _ in range(20):      
        gp = p[p]
        if np.array_equal(gp, p):
            break
        p = gp

    _, first_idx, inverse = np.unique(p, return_index=True, return_inverse=True)
    scan_rank = np.argsort(np.argsort(first_idx))   # rank by first-occurrence pos
    return scan_rank[inverse].reshape(H, W).astype(np.int32)


segment_union_find = segment_image


def load_image(path: str) -> np.ndarray:
    return np.array(Image.open(path).convert('L'), dtype=np.uint8)


def save_mask(labels: np.ndarray, path: str):
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)
    max_val = int(labels.max())
    if max_val <= 255:
        Image.fromarray(labels.astype(np.uint8), 'L').save(path)
    else:
        Image.fromarray(labels.astype(np.uint16), 'I;16').save(path)


def load_mask(path: str) -> np.ndarray:
    return np.array(Image.open(path)).astype(np.int32)
