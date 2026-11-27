"""Step 2-3 of proposal §3.1.2: lift a tile-local GEMM mask to the layer's
feature-map coordinate space.

Two transforms in series:

  step 1.5 (tile -> layer GEMM):  (i, j) tile-local
                                  + (m_chunk_offset, n_tile_offset) for the
                                    specific (WS/IS/OS) tile pass
                                  + accumulation across K-tile chunks
                                → (m, n) on the full layer GEMM matrix.

  step 2-3 (layer GEMM -> feature map):
       Conv2d:   (m, n) → (n_batch, c_out=n, h_out, w_out)
                 with (n_batch, h_out, w_out) = unravel(m, (N, H_out, W_out)).
       Linear:   (m, n) → (n_batch=m, out_features=n).

K-tile accumulation has a subtle property: a fault inside one K-tile pass
corrupts only that pass's partial sum; the K-tile sum at the layer level
gathers per-K contributions, so the corruption appears at the SAME (m, n)
cell that the corrupted tile element maps to. We therefore do not need
K-tile bookkeeping in the FM mapping itself — the per-pass tile mask
already targets the right (m, n).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ConvParams:
    """Geometry of a Conv2d layer (needed for inverse col2im)."""
    N: int          # batch
    C_in: int
    C_out: int
    H_in: int
    W_in: int
    kH: int
    kW: int
    stride_h: int
    stride_w: int
    pad_h: int
    pad_w: int

    @property
    def H_out(self) -> int:
        return (self.H_in + 2 * self.pad_h - self.kH) // self.stride_h + 1

    @property
    def W_out(self) -> int:
        return (self.W_in + 2 * self.pad_w - self.kW) // self.stride_w + 1


def tile_mask_to_layer_gemm_mask(
    tile_mask: set[tuple[int, int]],
    m_chunk_offset: int,
    n_tile_offset: int,
) -> set[tuple[int, int]]:
    """Shift a (m_in_tile, n_in_tile) mask by the tile's origin in the full
    GEMM matrix. Result coords live in the layer-level (M, N) GEMM frame.

    NOTE: This is dataflow-agnostic. The dataflow plugin's tile-pass iteration
    order determines what (m_chunk_offset, n_tile_offset) is for each pass;
    the caller (Algorithm 2's worker) looks that up from the pass index +
    plugin's deterministic tiling.
    """
    return {(m + m_chunk_offset, n + n_tile_offset) for (m, n) in tile_mask}


def conv2d_gemm_mask_to_feature_map_mask(
    gemm_mask: set[tuple[int, int]],
    cp: ConvParams,
) -> set[tuple[int, int, int, int]]:
    """Convert a layer-level Conv GEMM mask to feature-map coords.

    The Conv2d-via-im2col mapping in phase1/conv2d.py reshapes the GEMM result
    `(N*H_out*W_out, C_out)` into `(N, H_out, W_out, C_out)` then transposes
    to `(N, C_out, H_out, W_out)`. So:

        gemm (m, n)  -->  (n_batch, c_out=n, h_out, w_out)
        where (n_batch, h_out, w_out) = unravel(m, (N, H_out, W_out)).
    """
    H_out, W_out = cp.H_out, cp.W_out
    out: set[tuple[int, int, int, int]] = set()
    for (m, n) in gemm_mask:
        if not (0 <= m < cp.N * H_out * W_out):
            raise ValueError(f"m={m} outside layer GEMM rows ({cp.N*H_out*W_out})")
        if not (0 <= n < cp.C_out):
            raise ValueError(f"n={n} outside C_out ({cp.C_out})")
        n_batch = m // (H_out * W_out)
        rem = m % (H_out * W_out)
        h_out = rem // W_out
        w_out = rem % W_out
        out.add((n_batch, n, h_out, w_out))
    return out


def linear_gemm_mask_to_feature_map_mask(
    gemm_mask: set[tuple[int, int]],
    n_batch: int,
    out_features: int,
) -> set[tuple[int, int]]:
    """Linear is the identity case: GEMM result IS the feature map.

    `(m, n)` of the (N, out_features) GEMM → `(n_batch=m, out_feature=n)`.
    """
    out: set[tuple[int, int]] = set()
    for (m, n) in gemm_mask:
        if not (0 <= m < n_batch):
            raise ValueError(f"m={m} outside batch ({n_batch})")
        if not (0 <= n < out_features):
            raise ValueError(f"n={n} outside out_features ({out_features})")
        out.add((m, n))
    return out
