# Propagation models: what Stage 1 assumes and how to add another offloading

Stage 1 turns an upset of one register of one PE at one cycle into the output cells it corrupts. It needs no fault
injection because the cells follow from how the layer is offloaded to the array, not from the data. This release
implements and verifies one offloading: convolutions with unit dilation and one group and fully connected layers,
mapped by *im2col* at batch size one, with the tile order of the controller, under the weight-, input- and
output-stationary dataflows (WS, IS, OS). Any other offloading needs its own propagation model and a new run of Stage 1.

## The three parts of a propagation model

| Part | What it fixes | Code | Checked by |
|---|---|---|---|
| Tile propagation | Inside one pass: which cells of the output tile read the struck value, for every dataflow, register, PE and cycle | `phase1_fault_library/phase1/fault_mapping/routing.py` (`predict_tile_mask`, one rule set per dataflow) | Gate 11 (`tests/test_gate11_analytical_vs_rtl.py`): the predicted masks equal the cells that RTL injection corrupts, for every dataflow, register, PE and cycle of a 4x4 array |
| Pass schedule | The order of the tiles and the cycles of each pass | Loop order of each dataflow plugin (`phase1/dataflows/*.py`, `matmul()`), mirrored by `phase1/algorithm2/pass_resolver.py` (`PassMap`); the cycles of every pass come from one fault-free RTL simulation per layer (T-map) | Gate 3 (tiled GEMM bit-exact against NumPy), Gate 8 (`tests/test_gate8_model_profile.py`, T-maps) |
| Layer mapping | How the layer becomes a matrix product and how a GEMM cell maps back to the feature map | `phase1/conv2d.py` (`im2col`), `phase1/linear.py`, `phase1/fault_mapping/inverse_col2im.py` | Gates 4 to 6 (convolutions, fully connected layers, whole networks bit-exact against PyTorch), Gate 10 (spatial mapping) |

Stage 2 (`phase2_upset_evaluation/phase2/seuline/events.py`, `fullpop.py`) reads the same three parts; its tests in
`phase2_upset_evaluation/tests/seuline` check them against the cycle-accurate model of the array.

## Adding another offloading

- **Another tile order.** Change the loop order of `matmul()` in the dataflow plugin and the packing of the pass
  index in `PassMap` (`_pack_pass_idx`, `_unpack_pass_idx`, `tile_offset`). The tile propagation does not change. Rerun
  Gates 3, 8 and 11.
- **Another batch size.** *im2col* over B inputs gives B times more rows of the product, and a fully connected layer
  occupies B rows of the array instead of row 0. The tile propagation does not change, but one upset can now corrupt cells
  of several inputs of the batch. Stage 2 must then judge every input that the mask reaches, and the failure of an
  inference has to be defined for the batch. Not implemented in this release.
- **Another mapping of the layer** (for example a direct convolution without *im2col*). Write the product and its
  inverse map from GEMM cells to tensor coordinates, then rerun Gates 4 to 6 and 10. The tile propagation changes only if
  the operand that each PE holds changes.
- **Another dataflow** (for example row-stationary). It needs the RTL of its PE, a dataflow plugin, a rule set in
  `routing.py` and the whole gate sequence, from Gate 1 (one PE) to Gate 11.

In every case, trust the rates only after the masks of the new propagation model equal those of RTL injection (Gate 11)
and the T-maps of the new pass schedule come from the RTL (Gate 8).
