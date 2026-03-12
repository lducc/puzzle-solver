"""
Approach: best-buddies seeding → priority BFS expansion → heavy
pairwise + 3-cyclic swap refinement → border + exhaustive polish.
"""

import numpy as np
from PIL import Image
from typing import List, Tuple, Optional
from collections import Counter, deque
import random
import time


class PuzzleSolver:
    """
    Best-buddy seeded greedy solver with aggressive refinement.
    """

    def __init__(
        self,
        pieces: List[np.ndarray],
        D_LR: np.ndarray,
        D_TB: np.ndarray,
        bb_lr: List[Tuple[int, int]],
        bb_tb: List[Tuple[int, int]],
        grid_dims: Tuple[int, int],
        refine_rounds: int = 30,
    ):
        self.pieces = pieces
        self.n = len(pieces)
        self.D_LR = D_LR
        self.D_TB = D_TB
        self.bb_lr = bb_lr
        self.bb_tb = bb_tb
        self.rows, self.cols = grid_dims
        self.refine_rounds = refine_rounds

    def solve(self) -> np.ndarray:
        """Single BB-seeded greedy + heavy refinement."""
        print(f"\nSolver: {self.rows}x{self.cols}, {self.n} pieces")

        t0 = time.time()

        # Phase 1: Best-buddy seeded greedy placement
        grid = self._bb_seeded_greedy()
        cost_before = self._total_cost(grid)
        print(f"  Greedy placement done: cost={cost_before:.0f}")

        # Phase 2: Standard refinement (pairwise + 3-cyclic swaps)
        swaps = self._refine(grid)
        cost_mid = self._total_cost(grid)
        print(f"  Standard refinement: {swaps} swaps, cost={cost_mid:.0f}")

        # Phase 3: Multiple rounds of border + exhaustive refinement
        for polish_round in range(5):
            s1 = self._border_refine(grid)
            s2 = self._exhaustive_refine(grid)
            cost_now = self._total_cost(grid)
            print(f"  Polish round {polish_round+1}: {s1} border + {s2} exhaustive swaps, cost={cost_now:.0f}")
            if s1 + s2 == 0:
                break

        elapsed = time.time() - t0
        final_cost = self._total_cost(grid)
        print(f"\n  Final cost: {final_cost:.0f} (took {elapsed:.1f}s)")
        return grid

    def _bb_seeded_greedy(self) -> np.ndarray:
        """Greedy solver seeded with best-buddy segments."""
        grid = np.full((self.rows, self.cols), -1, dtype=int)
        placed = np.zeros(self.n, dtype=bool)

        # Build segments from best buddies
        segments = self._build_bb_segments()

        # Place largest segment
        if segments:
            seg = segments[0]
            min_r = min(r for r, c in seg)
            min_c = min(c for r, c in seg)
            for (r, c), piece in seg.items():
                nr, nc = r - min_r, c - min_c
                if 0 <= nr < self.rows and 0 <= nc < self.cols and not placed[piece]:
                    grid[nr, nc] = piece
                    placed[piece] = True

        # Priority greedy fill
        self._priority_fill(grid, placed)
        return grid



    def _priority_fill(self, grid: np.ndarray, placed: np.ndarray):
        """
        Fill empty cells using confidence-based ordering:
        1. More placed neighbors = higher priority
        2. Among same neighbor count, higher confidence (larger gap between
           best and second-best candidate) = higher priority
        """
        for _ in range(self.n * 2):
            frontier = []
            for r in range(self.rows):
                for c in range(self.cols):
                    if grid[r, c] >= 0:
                        continue
                    nn = self._count_neighbors(grid, r, c)
                    if nn > 0:
                        piece, score, confidence = self._best_piece_for_cell(grid, placed, r, c)
                        if piece >= 0:
                            # Sort key: more neighbors first, then higher confidence
                            frontier.append((-nn, -confidence, r, c, piece, score))

            if not frontier:
                break

            frontier.sort()
            _, _, r, c, piece, _ = frontier[0]

            if grid[r, c] >= 0 or placed[piece]:
                # Conflict — recompute
                continue

            grid[r, c] = piece
            placed[piece] = True

        # Fill remaining empty cells
        empty = [(r, c) for r in range(self.rows) for c in range(self.cols) if grid[r, c] < 0]
        remaining = list(np.where(~placed)[0])
        # For remaining, assign by best cost
        for r, c in empty:
            if not np.any(~placed):
                break
            piece, _, _ = self._best_piece_for_cell(grid, placed, r, c)
            if piece >= 0:
                grid[r, c] = piece
                placed[piece] = True
            else:
                rem = np.where(~placed)[0]
                if len(rem) > 0:
                    grid[r, c] = rem[0]
                    placed[rem[0]] = True

    def _count_neighbors(self, grid: np.ndarray, r: int, c: int) -> int:
        count = 0
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < self.rows and 0 <= nc < self.cols and grid[nr, nc] >= 0:
                count += 1
        return count

    def _best_piece_for_cell(self, grid, placed, r, c) -> Tuple[int, float, float]:
        """
        Find best unplaced piece for cell (r,c).
        Returns (piece_idx, score, confidence).
        Confidence = ratio of second_best / best (higher = more confident).
        """
        scores = np.zeros(self.n)
        cnt = 0

        if c > 0 and grid[r, c - 1] >= 0:
            scores += self.D_LR[grid[r, c - 1], :]
            cnt += 1
        if c < self.cols - 1 and grid[r, c + 1] >= 0:
            scores += self.D_LR[:, grid[r, c + 1]]
            cnt += 1
        if r > 0 and grid[r - 1, c] >= 0:
            scores += self.D_TB[grid[r - 1, c], :]
            cnt += 1
        if r < self.rows - 1 and grid[r + 1, c] >= 0:
            scores += self.D_TB[:, grid[r + 1, c]]
            cnt += 1

        if cnt == 0:
            return -1, np.inf, 0.0

        scores[placed] = np.inf
        sorted_idx = np.argsort(scores)
        best = sorted_idx[0]
        best_score = scores[best]

        if best_score == np.inf:
            return -1, np.inf, 0.0

        # Confidence: ratio of 2nd best to best (higher = more confident)
        second_score = scores[sorted_idx[1]] if len(sorted_idx) > 1 else best_score
        confidence = second_score / (best_score + 1e-10)

        return int(best), float(best_score), float(confidence)

    # ----------------------------------------------------------------
    # Best-buddy segment building
    # ----------------------------------------------------------------

    def _build_bb_segments(self) -> List[dict]:
        """Build connected segments from best-buddy pairs."""
        lr_right, lr_left = {}, {}
        tb_bottom, tb_top = {}, {}

        for i, j in self.bb_lr:
            if i not in lr_right and j not in lr_left:
                lr_right[i] = j
                lr_left[j] = i
        for i, j in self.bb_tb:
            if i not in tb_bottom and j not in tb_top:
                tb_bottom[i] = j
                tb_top[j] = i

        visited = set()
        segments = []

        for sp in range(self.n):
            if sp in visited:
                continue
            if not (sp in lr_right or sp in lr_left or sp in tb_bottom or sp in tb_top):
                continue

            seg = {}
            queue = deque([(sp, 0, 0)])
            visited.add(sp)

            while queue:
                piece, r, c = queue.popleft()
                seg[(r, c)] = piece
                for nb, dr, dc in [
                    (lr_right.get(piece), 0, 1), (lr_left.get(piece), 0, -1),
                    (tb_bottom.get(piece), 1, 0), (tb_top.get(piece), -1, 0),
                ]:
                    if nb is not None and nb not in visited:
                        visited.add(nb)
                        queue.append((nb, r + dr, c + dc))

            if len(seg) > 1:
                segments.append(seg)

        segments.sort(key=len, reverse=True)
        return segments

    # ----------------------------------------------------------------
    # Refinement (pairwise + 3-cyclic swaps)
    # ----------------------------------------------------------------

    def _cell_cost(self, grid: np.ndarray, r: int, c: int) -> float:
        """Cost of piece at (r,c) with its placed neighbors."""
        p = grid[r, c]
        if p < 0:
            return 0.0
        cost = 0.0
        if c < self.cols - 1 and grid[r, c + 1] >= 0:
            cost += self.D_LR[p, grid[r, c + 1]]
        if c > 0 and grid[r, c - 1] >= 0:
            cost += self.D_LR[grid[r, c - 1], p]
        if r < self.rows - 1 and grid[r + 1, c] >= 0:
            cost += self.D_TB[p, grid[r + 1, c]]
        if r > 0 and grid[r - 1, c] >= 0:
            cost += self.D_TB[grid[r - 1, c], p]
        return cost

    def _total_cost(self, grid: np.ndarray) -> float:
        """Total edge dissimilarity of the entire grid."""
        cost = 0.0
        for r in range(self.rows):
            for c in range(self.cols):
                p = grid[r, c]
                if p < 0:
                    continue
                if c < self.cols - 1 and grid[r, c + 1] >= 0:
                    cost += self.D_LR[p, grid[r, c + 1]]
                if r < self.rows - 1 and grid[r + 1, c] >= 0:
                    cost += self.D_TB[p, grid[r + 1, c]]
        return cost

    def _refine(self, grid: np.ndarray) -> int:
        """
        Aggressive refinement: pairwise swaps + 3-cyclic swaps.
        Focuses on the worst-fitting pieces each round.
        """
        total_swaps = 0
        all_cells = [(r, c) for r in range(self.rows) for c in range(self.cols)
                     if grid[r, c] >= 0]

        for round_idx in range(self.refine_rounds):
            swaps = 0

            # Sort cells by cost descending
            costs = [(self._cell_cost(grid, r, c), r, c) for r, c in all_cells]
            costs.sort(reverse=True)

            # Top 25% worst → try swapping each with all others
            n_worst = max(1, len(costs) // 4)
            for cost_a, ra, ca in costs[:n_worst]:
                pa = grid[ra, ca]
                best_imp = 0.0
                best_swap = None

                for _, rb, cb in costs:
                    if (ra, ca) == (rb, cb):
                        continue
                    pb = grid[rb, cb]

                    # Compute cost of both cells BEFORE swap
                    old_cost = self._cell_cost(grid, ra, ca) + self._cell_cost(grid, rb, cb)

                    # Swap
                    grid[ra, ca], grid[rb, cb] = pb, pa
                    new_cost = self._cell_cost(grid, ra, ca) + self._cell_cost(grid, rb, cb)
                    # Undo
                    grid[ra, ca], grid[rb, cb] = pa, pb

                    imp = old_cost - new_cost
                    if imp > best_imp:
                        best_imp = imp
                        best_swap = (rb, cb)

                if best_swap:
                    rb, cb = best_swap
                    grid[ra, ca], grid[rb, cb] = grid[rb, cb], grid[ra, ca]
                    swaps += 1

            # 3-cyclic swaps on worst pieces
            if round_idx < self.refine_rounds // 2:
                swaps += self._three_cycle_refine(grid, costs[:n_worst])

            total_swaps += swaps
            if swaps == 0:
                break

        return total_swaps

    def _three_cycle_refine(self, grid: np.ndarray, worst_cells: list) -> int:
        """Try 3-piece cyclic permutations: a→b, b→c, c→a."""
        swaps = 0
        all_cells = [(r, c) for r in range(self.rows) for c in range(self.cols)]
        n_samples = min(30, len(worst_cells))

        for _, ra, ca in worst_cells[:n_samples]:
            pa = grid[ra, ca]
            # Sample random pairs for the cycle
            sample = random.sample(all_cells, min(50, len(all_cells)))

            best_imp = 0.0
            best_cycle = None

            for rb, cb in sample:
                if (ra, ca) == (rb, cb):
                    continue
                pb = grid[rb, cb]

                for rc, cc in sample:
                    if (rc, cc) in ((ra, ca), (rb, cb)):
                        continue
                    pc = grid[rc, cc]

                    old = (self._cell_cost(grid, ra, ca) +
                           self._cell_cost(grid, rb, cb) +
                           self._cell_cost(grid, rc, cc))

                    # Cycle: a→b→c→a (pa goes to rb,cb; pb goes to rc,cc; pc goes to ra,ca)
                    grid[ra, ca], grid[rb, cb], grid[rc, cc] = pc, pa, pb
                    new = (self._cell_cost(grid, ra, ca) +
                           self._cell_cost(grid, rb, cb) +
                           self._cell_cost(grid, rc, cc))
                    grid[ra, ca], grid[rb, cb], grid[rc, cc] = pa, pb, pc

                    imp = old - new
                    if imp > best_imp:
                        best_imp = imp
                        best_cycle = (rb, cb, rc, cc)

            if best_cycle:
                rb, cb, rc, cc = best_cycle
                pa, pb, pc = grid[ra, ca], grid[rb, cb], grid[rc, cc]
                grid[ra, ca], grid[rb, cb], grid[rc, cc] = pc, pa, pb
                swaps += 1

        return swaps

    def _border_refine(self, grid: np.ndarray) -> int:
        """
        Exhaustively check all border pieces against all interior pieces.
        Border pieces (especially corners) have fewer neighbor constraints,
        making them more prone to misplacement.
        """
        swaps = 0
        border_cells = set()
        all_cells = []

        for r in range(self.rows):
            for c in range(self.cols):
                if grid[r, c] < 0:
                    continue
                all_cells.append((r, c))
                if r == 0 or r == self.rows - 1 or c == 0 or c == self.cols - 1:
                    border_cells.add((r, c))

        for ra, ca in border_cells:
            pa = grid[ra, ca]
            best_imp = 0.0
            best_swap = None

            for rb, cb in all_cells:
                if (ra, ca) == (rb, cb):
                    continue
                pb = grid[rb, cb]

                old_cost = self._cell_cost(grid, ra, ca) + self._cell_cost(grid, rb, cb)
                grid[ra, ca], grid[rb, cb] = pb, pa
                new_cost = self._cell_cost(grid, ra, ca) + self._cell_cost(grid, rb, cb)
                grid[ra, ca], grid[rb, cb] = pa, pb

                imp = old_cost - new_cost
                if imp > best_imp:
                    best_imp = imp
                    best_swap = (rb, cb)

            if best_swap:
                rb, cb = best_swap
                grid[ra, ca], grid[rb, cb] = grid[rb, cb], grid[ra, ca]
                swaps += 1

        return swaps

    def _exhaustive_refine(self, grid: np.ndarray) -> int:
        """
        Final pass: check EVERY cell against every other cell for beneficial swaps.
        More thorough than the worst-25% heuristic but more expensive.
        """
        swaps = 0
        all_cells = [(r, c) for r in range(self.rows) for c in range(self.cols)
                     if grid[r, c] >= 0]

        for ra, ca in all_cells:
            pa = grid[ra, ca]
            best_imp = 0.0
            best_swap = None

            for rb, cb in all_cells:
                if (ra, ca) == (rb, cb):
                    continue
                pb = grid[rb, cb]

                old_cost = self._cell_cost(grid, ra, ca) + self._cell_cost(grid, rb, cb)
                grid[ra, ca], grid[rb, cb] = pb, pa
                new_cost = self._cell_cost(grid, ra, ca) + self._cell_cost(grid, rb, cb)
                grid[ra, ca], grid[rb, cb] = pa, pb

                imp = old_cost - new_cost
                if imp > best_imp:
                    best_imp = imp
                    best_swap = (rb, cb)

            if best_swap:
                rb, cb = best_swap
                grid[ra, ca], grid[rb, cb] = grid[rb, cb], grid[ra, ca]
                swaps += 1

        return swaps


def assemble_image(
    grid: np.ndarray,
    pieces: List[np.ndarray],
    target_h: Optional[int] = None,
    target_w: Optional[int] = None,
) -> Image.Image:
    """Stitch the solved grid into a single output image."""
    rows, cols = grid.shape

    if target_h is None or target_w is None:
        size_counts = Counter((p.shape[0], p.shape[1]) for p in pieces)
        (target_h, target_w), _ = size_counts.most_common(1)[0]

    result = np.zeros((rows * target_h, cols * target_w, 3), dtype=np.uint8)
    for r in range(rows):
        for c in range(cols):
            idx = grid[r, c]
            if idx < 0:
                continue
            piece = pieces[idx]
            ph, pw = piece.shape[:2]
            y, x = r * target_h, c * target_w
            py, px = min(ph, target_h), min(pw, target_w)
            result[y:y + py, x:x + px, :] = piece[:py, :px, :].astype(np.uint8)

    return Image.fromarray(result)
