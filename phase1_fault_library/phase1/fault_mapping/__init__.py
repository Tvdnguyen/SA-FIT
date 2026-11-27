"""Analytical 3-step spatial mapping (proposal §3.1.2).

Algorithm 2's empirical loop runs faulty RTL and diffs vs golden, giving
mask_coords directly. The functions here implement the alternative
**analytical** path: from `(dataflow, PE_r, PE_c, register, local_cycle)`
predict which `(c_out, h, w)` cells on the layer's output feature map will
be corrupted, without running any RTL. Used for:

  - Cross-validation of Algorithm 2's empirical output.
  - Pattern-shape classification (single / row_group / multi_channel)
    written into the Parquet library.
  - Fast pre-flight estimation of library size per layer.

Pipeline (per proposal §3.1.2 last paragraph):

  1. Fault materializes at PE(r,c) on the SA grid.
  2. Dataflow routing rules → set of (i,j) on the 2D GEMM output tile.
  3. Inverse col2im → set of (c_out, h, w) on the 3D feature map.

This package exposes:
  - `predict_tile_mask(dataflow, ...)`      — step 1
  - `tile_mask_to_layer_gemm_mask(...)`     — step 1.5 (tile → full layer)
  - `gemm_mask_to_feature_map_mask(...)`    — step 2 (Conv) or identity (FC)
"""

from .routing import (
    PatternShape,
    Register,
    predict_tile_mask,
    classify_pattern,
)
from .inverse_col2im import (
    tile_mask_to_layer_gemm_mask,
    conv2d_gemm_mask_to_feature_map_mask,
    linear_gemm_mask_to_feature_map_mask,
)
from .empirical import (
    empirical_tile_mask,
    random_nonzero_int8,
    default_work_dir,
)
from .routing import TileDims

__all__ = [
    "PatternShape",
    "Register",
    "TileDims",
    "predict_tile_mask",
    "classify_pattern",
    "tile_mask_to_layer_gemm_mask",
    "conv2d_gemm_mask_to_feature_map_mask",
    "linear_gemm_mask_to_feature_map_mask",
    "empirical_tile_mask",
    "random_nonzero_int8",
    "default_work_dir",
]
