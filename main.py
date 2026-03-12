"""
Jigsaw Puzzle Solver — Edit FOLDER/OUTPUT below and run: python main.py
"""

import time
from utils import load_pieces, normalize_pieces, compute_compatibility, find_best_buddies, detect_grid_dims
from solver import PuzzleSolver, assemble_image

# ============================================================
FOLDER = "1"              # folder containing puzzle pieces
OUTPUT = "result_1.jpg"   # output filename
# ============================================================

pieces, filenames = load_pieces(FOLDER)
pieces = normalize_pieces(pieces)

grid_dims = detect_grid_dims(len(pieces), pieces)

t0 = time.time()
D_LR, D_TB = compute_compatibility(pieces)
print(f"  Compatibility: {time.time() - t0:.1f}s")

bb_lr, bb_tb = find_best_buddies(D_LR, D_TB)

solver = PuzzleSolver(pieces, D_LR, D_TB, bb_lr, bb_tb, grid_dims)
grid = solver.solve()

result = assemble_image(grid, pieces)
result.save(OUTPUT, quality=95)
print(f"\nSaved: {OUTPUT} ({result.size[0]}x{result.size[1]})")
