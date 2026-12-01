"""P8 neural surrogate for Heston implied-vol surfaces.

`space` and `data` need only NumPy (and the Rust core for fast generation); `model`,
`train` and `calibrate` need PyTorch (`pip install -e ".[ml]"`).
"""

from volplatform.surrogate.space import K_GRID, NAMES, T_GRID, in_range, sample_params

__all__ = ["K_GRID", "NAMES", "T_GRID", "in_range", "sample_params"]
