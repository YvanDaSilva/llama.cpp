# homelab-perf — raw data for HOMELAB-RDNA4-PERF.md

Collected on neptune (AMD Radeon AI PRO R9700, gfx1201/RDNA4, RADV Mesa 26.3.1,
llama.cpp fork `058b082e6` + profiling shell `6711315`), Dec 2026.
The narrative and full tables are in `../HOMELAB-RDNA4-PERF.md`.

| file | what |
|---|---|
| `vk-perf-logger-8k-batch4.err` | raw stderr of `GGML_VK_PERF_LOGGER=1` (and `_FREQUENCY=1`) for one ~8K-token prompt / 64-token generation with the Qwen4-35B-A3B-Unbound IQ4_XS model + DFlash2 drafter, n=4 verify batch, ctx 16384, parallel 1. Repeated `Vulkan Timings:` blocks; the last complete one is transcribed in the doc §7. |
| `test-backend-ops-rdna4.txt` | raw `test-backend-ops perf` result lines on the R9700 (`GGML_VK_VISIBLE_DEVICES=1`) for our q8_0 dense shapes and MoE iq4_xs shapes (plus upstream reference cases). |
| `test-backend-ops-shapes.diff` | the local patch to `tests/test-backend-ops.cpp` that registers the Qwen4-Unbound shapes in `make_test_cases_perf()`. |
| `op-metrics.csv` | the same test-backend-ops numbers in CSV: type, m, n, k, us/run, MFLOP, TFLOPS, % of 640 GB/s. |
| `perf-logger-op-breakdown.csv` | the in-model profile table in CSV: op, count, avg_us, total_us, GFLOPS, share of the 25,865 us graph. |
| `metrics.csv` | all throughput measurements (served configs, llama-bench Vulkan vs ROCm, config experiments, ub 512 vs 2048, Dec 14 MMVQ recheck) in CSV. |
| `mmvq-ab.csv` | Dec 14 A/B: `GGML_VK_FORCE_MMVQ=1` on our q8_0 and MoE iq4_xs shapes, and end-to-end served 64K with/without it (incl. the garbage-output finding). |
| `served-64k-mmvq-runs.txt` | the 4 served 64K runs (timings + first 120 chars of output): base, mmvq, mmvq2, base2. |
| `ab-mmvq-served.sh` | the manual-server A/B script used (unload → server :8099 on ctx 65536 → `/v1/completions` → kill). |
| `bench-prompt-64k.json` | the 64,891-token benchmark request used for all served 64K numbers (greedy, cache_prompt=false, max_tokens 128). |
| `prof64k-decoder-block.txt` | one target-model decode graph from the 64K `GGML_VK_PERF_LOGGER=1` run (block 269): FLASH_ATTN_EXT k=65024 4%, elementwise ~34%, q8_0 dense ~35%, MoE ~16%. |

Notes / caveats
- The perf logger adds per-dispatch timestamp overhead: absolute times are
  inflated (tg 173 -> 21 tok/s while enabled); use **shares** only.
- `% of 640 GB/s` is approximate (derived from MFLOP/run and the weight
  type's bytes/element), not a hardware counter.
- Cold vs warm page cache matters: first llama-bench run after
  `drop_caches` gives ~1168/82 at 4K vs ~3650/122 warm.
