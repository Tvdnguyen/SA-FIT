# Fault injection on the PYNQ-Z2 board (paper paper 1, Table III)

Statistical fault injection on the PYNQ-Z2 (Zynq-7020). Each run of the network carries one upset, a single bit
flip of one datapath flip-flop of the 8x8 array at one clock edge, drawn uniformly over the flip-flops and cycles
that the injector reaches in one inference.

- 16,519 upsets per campaign, seed 20261028, image pool `all` (its size is `image_pool` in each file).
- The campaigns ran from 2026-10-28 to 2026-10-30. The board clock is wrong (it reads 2025-08), so the dates in
  `progress.txt` and the file times are off; the elapsed times are valid.
- Host scripts: `fpga_validation/host` (`fv_sfi.py`, `fv_pack.py`, `fv_replay.py`), not in this commit. Their md5
  sums, and those of the bitstreams and network packages, are in `PROVENANCE.txt`.
- `sfi_<network>_<dataflow>_acc<W>_all.json`: one campaign, `summary` plus one record per upset in `rows`
  (layer, PE, register, bit, cycle, image, fail); `.log` is its console output.
- `clean_board_<network>.npy`: fault-free classes computed on the board.
  `clean_<network>_<dataflow>_acc<W>.json`: fault-free check of a sized-accumulator bitstream (20 images, no mismatch).

FIT at full utilization, in units of 1e-4 FIT: `9.09e-5 * F / N_run * 1e4`, with
`F = summary.fail_bitcycles_per_inference`, its 95 % Clopper-Pearson bounds `summary.fail_bitcycles_per_inference_cp95`,
and `N_run` = 17,259 (LeNet-5, WS), 59,552 (keyword-spotting CNN, OS), 88,496 (traffic-sign CNN, IS),
514,176 (COLT, OS).

| Campaign | Board FIT [95 % CI] (1e-4) | Framework (1e-4) |
|---|---|---|
| LeNet-5, WS, 32 bits | 1.13 [0.45, 2.33] | 1.81 |
| LeNet-5, WS, 19 bits | 0.35 [0.07, 1.03] | 0.36 |
| Keyword-spotting CNN, OS, 32 bits | 44.2 [39.1, 49.8] | 41.3 |
| Keyword-spotting CNN, OS, 22 bits | 18.0 [15.1, 21.2] | 17.2 |
| Traffic-sign CNN, IS, 32 bits | 10.8 [8.3, 13.7] | 11.0 |
| Traffic-sign CNN, IS, 19 bits | 2.18 [1.29, 3.44] | 2.70 |
| COLT, OS, 32 bits | 25.7 [21.8, 30.1] | 23.6 |
| COLT, OS, 22 bits | 10.4 [8.3, 13.0] | 9.72 |
