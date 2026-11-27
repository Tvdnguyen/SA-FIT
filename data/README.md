# Data

Each run folder keeps the `PROVENANCE.txt` written by its job: date, job id, node, code version and inputs. Paths in
these files refer to the cluster where the runs were made.

| Folder | Content |
|---|---|
| `stage2_samples/samples_8x8_sized_accumulator.tgz` | The Stage 2 samples of the 8x8 array, one file per network, dataflow and layer: the drawn register-cycles, their test inputs and their failing bits, judged with the sized accumulator. Extract with `tar xzf` before running `acefit.py`. |
| `fit_8x8/` | Stage 3 on these samples: FIT per layer with bootstrap draws (`acefit_w_<network>`), temporal redundancy of the layers (`schedule/`), FIT per PE (`pefit_w`), dataflow selection (`dfsel_w`). |
| `fit_8x8_32bit/` | The same FIT summaries with the 32-bit accumulator, one folder per network. |
| `mitigation/crossfit/` | FIT of the five critical PEs ranked on one half of the sample and read on the other. |
| `mitigation/accwprot/`, `mitigation/accwtmrall/` | Lookup tables, flip-flops and timing of the protected arrays after implementation (Vivado). |
| `validation/board/` | PYNQ-Z2 campaigns: uniform fault injection (`board_sfi_pynqz2`, `board_bmc_pynqz2`), mitigations (`board_bmc_pynqz2/bmc`), their aggregation (`bmc_agg_*`), the RTL replay of the board rows (`bmc_rtl_*`, `bmc_tb_*`, `bmc_pair_tb_*`) and the builds of the protected bitstreams (`fv_fpga_tmr_*`). |
| `validation/rtl_monte_carlo/` | RTL Monte Carlo: aggregates of the uniform and protected campaigns (`mc_agg_final`, `mc_agg_uniform_final`, `mc_protected`), the framework on the campaign space (`mc_fw_space_*`), the replays (`mc_replay_*`) and the TMR gate (`mc_tmr_gate_*`). |
| `timing/` | Time of each stage (`stagetiming_*`, `papertiming_*`), the same upsets judged by Stage 2 and injected into the RTL (`same_workload_*`), and the timing of the other tools on the same machine (`frame_2026-11-06`). |
| `array_size/` | Dataflow selection and FIT on 16x16 and 32x32 arrays. |
| `software_fi/` | Software fault injection on layer outputs, the baseline of the comparison. |
