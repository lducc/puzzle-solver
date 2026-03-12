# Jigsaw Puzzle Solver (Type 1)

Reassembles shuffled square puzzle pieces into the original image using SSD edge compatibility and best-buddies greedy placement with aggressive refinement.

## Requirements

```bash
pip install numpy pillow
```

## Usage

1. Edit `FOLDER` and `OUTPUT` at the top of `main.py`
2. Run `python main.py`

## Files

| File | Purpose |
|------|---------|
| `main.py` | Entry point — edit settings and run |
| `solver.py` | Greedy solver + refinement |
| `utils.py` | Piece loading, compatibility, best-buddies |
