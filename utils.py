
import os
import numpy as np
from PIL import Image
from typing import List, Tuple
from collections import Counter


def load_pieces(folder: str) -> Tuple[List[np.ndarray], List[str]]:
    """Load all puzzle piece images from a folder as float64 RGB arrays."""
    filenames = sorted([
        f for f in os.listdir(folder)
        if f.lower().endswith(('.jpg', '.jpeg', '.png'))
    ])
    pieces = []
    for fname in filenames:
        img = Image.open(os.path.join(folder, fname)).convert("RGB")
        pieces.append(np.array(img, dtype=np.float64))
    print(f"Loaded {len(pieces)} pieces from '{folder}'")
    if pieces:
        print(f"  Piece size: {pieces[0].shape[1]}x{pieces[0].shape[0]}")
    return pieces, filenames


def normalize_pieces(pieces: List[np.ndarray]) -> List[np.ndarray]:
    """Crop all pieces to the minimum dimensions (avoids black gaps from size mismatches)."""
    min_h = min(p.shape[0] for p in pieces)
    min_w = min(p.shape[1] for p in pieces)
    sizes = Counter((p.shape[0], p.shape[1]) for p in pieces)
    if len(sizes) > 1:
        print(f"  Normalizing pieces: {dict(sizes)} → {min_h}x{min_w}")
    return [p[:min_h, :min_w, :] for p in pieces]


def compute_compatibility(pieces: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute pairwise edge dissimilarity using SSD on the 1-pixel boundary
    strip in RGB space. Also uses a prediction-based component: for pieces
    placed side by side, the pixel gradient across the seam should be
    consistent with gradients inside each piece.

    D_LR[i, j] = cost of placing piece j to the RIGHT of piece i
    D_TB[i, j] = cost of placing piece j BELOW piece i
    """
    n = len(pieces)

    # Crop to uniform size
    norm_pieces = normalize_pieces(pieces)

    # Extract 1-pixel boundary strips
    right_col = np.array([p[:, -1, :].ravel() for p in norm_pieces])    # (N, H*3)
    left_col  = np.array([p[:, 0, :].ravel() for p in norm_pieces])
    bot_row   = np.array([p[-1, :, :].ravel() for p in norm_pieces])    # (N, W*3)
    top_row   = np.array([p[0, :, :].ravel() for p in norm_pieces])

    # Prediction-based: extrapolate from the 2nd-to-last column/row
    right_pred = np.array([(2 * p[:, -1, :] - p[:, -2, :]).ravel() for p in norm_pieces])
    left_pred  = np.array([(2 * p[:, 0, :] - p[:, 1, :]).ravel() for p in norm_pieces])
    bot_pred   = np.array([(2 * p[-1, :, :] - p[-2, :, :]).ravel() for p in norm_pieces])
    top_pred   = np.array([(2 * p[0, :, :] - p[1, :, :]).ravel() for p in norm_pieces])

    D_LR = np.zeros((n, n))
    D_TB = np.zeros((n, n))

    print("Computing pairwise compatibility (RGB SSD + prediction)...")
    for i in range(n):
        # Direct SSD: right edge of i vs left edge of j
        diff_direct = right_col[i] - left_col  # (N, D)
        ssd_direct = np.sum(diff_direct ** 2, axis=1)

        # Prediction SSD: predicted left edge of j (from i) vs actual left edge of j
        diff_pred = right_pred[i] - left_col
        ssd_pred = np.sum(diff_pred ** 2, axis=1)

        # Combined: prediction captures gradient continuity across the seam
        D_LR[i] = 0.65 * ssd_direct + 0.35 * ssd_pred

        # TB
        diff_direct = bot_row[i] - top_row
        ssd_direct = np.sum(diff_direct ** 2, axis=1)
        diff_pred = bot_pred[i] - top_row
        ssd_pred = np.sum(diff_pred ** 2, axis=1)
        D_TB[i] = 0.65 * ssd_direct + 0.35 * ssd_pred

    np.fill_diagonal(D_LR, np.inf)
    np.fill_diagonal(D_TB, np.inf)

    finite_lr = D_LR[D_LR < np.inf]
    finite_tb = D_TB[D_TB < np.inf]
    print(f"  D_LR range: [{finite_lr.min():.0f}, {finite_lr.max():.0f}], median={np.median(finite_lr):.0f}")
    print(f"  D_TB range: [{finite_tb.min():.0f}, {finite_tb.max():.0f}], median={np.median(finite_tb):.0f}")

    return D_LR, D_TB


def find_best_buddies(
    D_LR: np.ndarray,
    D_TB: np.ndarray
) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
    """Find best-buddy pairs: mutual best matches in each direction."""
    n = D_LR.shape[0]

    best_right = np.argmin(D_LR, axis=1)
    best_left = np.argmin(D_LR, axis=0)
    bb_lr = [(i, int(best_right[i])) for i in range(n) if best_left[best_right[i]] == i]

    best_bottom = np.argmin(D_TB, axis=1)
    best_top = np.argmin(D_TB, axis=0)
    bb_tb = [(i, int(best_bottom[i])) for i in range(n) if best_top[best_bottom[i]] == i]

    print(f"  Best buddies: {len(bb_lr)} LR pairs, {len(bb_tb)} TB pairs")
    return bb_lr, bb_tb


def detect_grid_dims(n_pieces: int, pieces: List[np.ndarray]) -> Tuple[int, int]:
    """Auto-detect grid dimensions (rows, cols) from piece count."""
    factors = []
    for i in range(1, int(n_pieces ** 0.5) + 1):
        if n_pieces % i == 0:
            j = n_pieces // i
            factors.append((i, j))
            if i != j:
                factors.append((j, i))

    if not factors:
        for extra in range(1, 10):
            for i in range(2, int((n_pieces + extra) ** 0.5) + 1):
                if (n_pieces + extra) % i == 0:
                    j = (n_pieces + extra) // i
                    print(f"  Warning: Using {i}x{j} grid ({i*j - n_pieces} empty)")
                    return (i, j)

    piece_h, piece_w = pieces[0].shape[:2]
    best = min(factors, key=lambda rc: abs(np.log((rc[1] * piece_w) / (rc[0] * piece_h))))
    print(f"  Detected grid: {best[0]} rows x {best[1]} cols = {best[0]*best[1]} cells")
    return best
