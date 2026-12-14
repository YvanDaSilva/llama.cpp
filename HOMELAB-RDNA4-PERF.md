# HOMELAB RDNA4 / Vulkan perf findings (neptune)

Working notes from the Dec 2026 investigation of llama.cpp on the homelab
RDNA4 host neptune: setup, measurements, experiments, op-level ceilings,
in-model profile, upstream triage and open threads. Companion to
`HOMELAB-FORK.md`.

Raw artifacts (perf-logger log, test-backend-ops output, CSV metrics) are in
[`homelab-perf/`](homelab-perf/README.md).

---

## 1. Hardware / stack

| | |
|---|---|
| Host | neptune (router host) |
| CPU / RAM | AMD Ryzen 9 9950X3D, 91 GiB |
| GPU 1 | AMD Radeon AI PRO R9700 — Navi 48, gfx1201 (RDNA4), 32 GB GDDR6, ~640 GB/s, 64 CU, 32624 MiB VRAM (31.86 GiB) |
| GPU 2 | AMD Radeon RX 9070 XT — gfx1201, 16 GB GDDR6, 16304 MiB (15.92 GiB) |
| GPU 0 | Ryzen iGPU Radeon 610M (RADV RAPHAEL_MENDOCINO, UMA, 2 GiB VRAM / 47 GiB shared) |
| Kernel | 7.3.7 (`amd_iommu=on`, `amdgpu.lockup_timeout=5000,10000,10000,5000`) |
| Vulkan | RADV, Mesa 26.3.1 |
| MCLK | 1258 MHz (max; `pp_dpm_mclk` shows `5: 1258Mhz *`) |
| PCIe ASPM | policy = `default` (not performance) |
| perf_event_paranoid | 2 (fine as root) |
| llama.cpp | fork `YvanDaSilva/llama.cpp`, `testing-t3-resync` @ `058b082e6` → `/nix/store/ph37m90a3z92fkz06n3fn6iv37ka14gp-llama-cpp-1.1.0` |

### 1.1 Vulkan device numbering (important)

`ggml_vulkan` enumerates by device index, **iGPU first**:

```
Vulkan0 = Ryzen iGPU (RADV RAPHAEL_MENDOCINO, uma, 47 GiB shared, warp 32)
Vulkan1 = Radeon AI PRO R9700 (RADV GFX1201, warp 64, matrix cores KHR_coopmat_m1,
          fp16 dot2, bf16:1, int dot:1, fp4:0)
Vulkan2 = Radeon RX 9070 XT (same caps as the R9700)
```

ROCm is hidden in the production env (`CUDA_VISIBLE_DEVICES=-1
HIP_VISIBLE_DEVICES=-1 ROCM_VISIBLE_DEVICES=-1`). That does **not** change the
Vulkan ordering. `ROCm0` = R9700, `ROCm1` = 9070 XT, `ROCm2` = iGPU when ROCm
is visible.

Consequence found: all 20 presets in `nix-conf/unxtra/cfgs/llama-presets.ini`
had `device = Vulkan0,Vulkan1` + `tensor-split = 2,1`, intending the two
discrete cards — but Vulkan0 is the iGPU. Fixed (see §5/§12).

### 1.2 PCIe topology / P2P

```
00:01.1 ─ 01:00.0 ─ 02:00.0 ─ 03:00.0   R9700   (PCIe 5.0 x8 to root port)
00:01.3 ─ 05:00.00 ─ 06:00.0 ─ 07:00.0  9070 XT (PCIe 5.0 x8 to root port)
00:08.1 ─ 7e:00.0                        Radeon 610M iGPU
```

- Separate root ports of the CPU IO die — no shared PCIe switch, no XGMI
  (`/sys/class/kfd/kfd/topology/nodes/*/properties` → `hive_id 0` for all).
- PCIe **ACS enabled**: `ACSCtl: SrcValid+ TransBlk- ReqRedir+ CmpltRedir+
  UpstreamFwd+ EgressCtrl- DirectTrans-` → peer TLPs redirected upstream,
  Linux `pci_p2pdma` refuses P2P. (`amdgpu` params `pcie_p2p=Y`,
  `use_xgmi_p2p=1` are set but not sufficient.)
- ggml-vulkan has no P2P path anyway (cross-device copies staged through
  host-visible buffers). Measured: 2-GPU split 3× slower, KV-in-host 11×
  slower (see §5).

---

## 2. Model, files, metadata

Model: **Qwen4-35B-A3B-Unbound** (nokeepai, v1.4) **IQ4_XS** — copied from the
MacBook HF cache (splash download), not fetched on the host.

### 2.1 Files on neptune

| path | size | content |
|---|---:|---|
| `models/gguf/Qwen4-35B-A3B-Unbound-IQ4_XS-00001-of-00002.gguf` | 20,707,090,560 B (20.7 GB) | the model (911 tensors, blocks 0–40, incl. MTP/nextn head) |
| `models/gguf/Qwen4-35B-A3B-Unbound-IQ4_XS-00002-of-00002.gguf` | 11,520,258,240 B (11.5 GB) | **only** `per_layer_token_embd.weight` [128 × 160,003,584] IQ4_NL (PLE/engram table); `split.no=1`, `split.count=2`, `split.tensors.count=912` |
| `models/gguf/mmproj-Qwen4-35B-A3B-Unbound-BF16.gguf` | 902,822,592 B | vision projector |
| `drafts/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf` | 240,356,608 B | DFlash2 drafter (incoai Qwen4-35B-A3B-DFlash2) |
| `drafts/Qwen4-35B-A3B-DFlash2-src-incoai.safetensors` | 790,326,328 B | source copy of the drafter (safetensors) |

Model card (`nokeepai/Qwen4-35B-A3B-Unbound-GGUF`, v1.4): *"The second file
holds the embedding table, which you can keep in system RAM"*; tested command
uses `-ot per_layer_token_embd=CPU`. Also: recommended sampling `--temp 0.7
--top-p 0.95 --top-k 20 --repeat-penalty 1.0`, `--jinja`; Q4_K_M is the card's
suggested starter quant (37.31 GB: 23.23 main + 14.08 table), IQ4_XS is 32.23
(20.71 + 11.52); `-Paired` variants exist for mixed gate/up experts; the
`1207` **MTP head is in part 1**; optional standalone mmproj BF16/Q8_0.

### 2.2 Model metadata (shard 1)

- arch `qwen4exp`, 911 tensors, block_count 40, `nextn_predict_layers = 1`
- attention: `head_count = 16`, `head_count_kv = 2`, `rope.dimension_count = 64`
  (head dim 64), 10 KV (full-attention) layers of 40 (`full_attention_interval`
  = 4 → 30 linear/GDN layers); KV/token at q8_0 = 10.6 KiB
- MoE: `expert_count = 256`, `expert_used_count = 8`,
  `expert_feed_forward_length = 512` (shared 512)
- embedding_length 2048; `embedding_length_per_layer_input = 128`
- PLE: `layers = [1]`, `ngram_size = 3`, `heads_per_ngram = 8` (→ n_heads 16),
  `conv_kernel = 4`, `eos_token_id = 248044`, `image_token_id = 248056`,
  head_offsets/head_vocab_sizes arrays (16 entries each, ~10M per head →
  rows = 160,003,584)
- MTP/nextn tensors (6): `blk.40.nextn.{eh_proj,enorm,hnorm,hc_head_norm,
  hc_head_up,hc_head_down}.weight`
- tensor type counts (shard 1): q8_0 ×384, f32 ×365, iq4_xs ×120 (MoE
  experts), iq1_m ×25, q4_0 ×17

### 2.3 Draft model metadata (`Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf`)

`dflash.block_count 5`, `dflash.embedding_length 2048`,
`dflash.feed_forward_length 6144`, `dflash.attention.head_count 16`,
`head_count_kv 2`, `dflash.block_size 8`, `dflash.selector_top_k > 0`
(→ draft-dflash2), `mask_token_id 248077`, `n_extract 5`
(target_layer_ids_n 5). Source config (incoai repo): hidden 2048, vocab
248320, 5 layers, 16 heads, sliding_window 2048, rope_theta 1e7.

---

## 3. Preset & runtime config in use

`nix-conf/unxtra/cfgs/llama-presets.ini` →
`[Qwen4-35B-A3B-Unbound-IQ4_XS-dflash2]` (boot default, `load-on-startup = 1`):

```ini
model            = /srv/llm-models/models/gguf/Qwen4-35B-A3B-Unbound-IQ4_XS-00001-of-00002.gguf
spec-draft-model = /srv/llm-models/drafts/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf
mmproj           = /srv/llm-models/models/gguf/mmproj-Qwen4-35B-A3B-Unbound-BF16.gguf
ctx-size         = 524288
load-on-startup  = 1
cache-type-k     = q8_0
cache-type-v     = q8_0
parallel         = 2
device           = Vulkan1
override-tensor  = per_layer_token_embd=CPU
kv-offload       = 1
spec-type        = draft-dflash
```

No `lora` (the Unbound model does not need the Cyber LoRA). No
`spec-draft-n-max` / `p-min` → llama.cpp defaults.

Router-level args (`orbit.yaml` `ai.nodes.neptune.extra_args` → child argv):

```
--host :: --port 8000 --models-dir /srv/llm-models/models
--rpc jupiter.local:50052,saturn.local:50052    (declared; excluded by --device)
--main-gpu 0 --batch-size 8192 --ubatch-size 512
--models-preset /etc/llama/presets.ini --models-max 1
--kv-unified --video-ffmpeg-dir /run/current-system/sw/bin
```

Effective child argv (verified): includes `--device Vulkan1`,
`--override-tensor per_layer_token_embd=CPU`, `--kv-offload`, `--kv-unified`,
`--parallel 2`, `--ctx-size 524288`, `--cache-type-k/v q8_0`,
`--model-draft …DFlash2-Q4_K_M.gguf --spec-type draft-dflash`, `--mmproj …`.

DFlash2 spec settings (from child log): `draft-dflash2` impl,
`n_max=3, n_min=0, p_min=0.00`, `block_size=8`, `mask_token_id=248077`,
`n_extract=5`. Draft runs on `Vulkan1` (R9700) — llama.cpp pins the draft to
`devices[main_gpu]` (`common/speculative.cpp`), so per-round target features
("DFlash target features via device buffer") stay on the same GPU.
Adaptive draft depth (`draft-dflash-adaptive`) exists on a branch but was
measured slower and is **not** deployed.

VRAM state with this preset: R9700 **29.7 GiB / 31.9** (model 20.7 + KV +
compute + draft), 9070 XT ~0.06 GiB (idle), iGPU ~0.02 GiB, PLE table in
system RAM (lazy mmap).

---

## 4. Throughput

### 4.1 Served (Unbound IQ4_XS + DFlash2, R9700 only, table CPU)

| prompt | prefill | decode | draft |
|---|---:|---:|---|
| 64,891 tok (64K) | **2,666–2,675 tok/s** | **169–176 tok/s** | 91/105 (87%), 3.6 tok/round |
| 64,891 tok (64K), Dec 14 recheck (ctx 65536, par 1, b8192 ub512) | 2,544 / 2,564 | **172.5 / 173.3** | 91/105 (87%) |
| 421 tok | 1,654 tok/s | 154–157 tok/s | 95/95 (100%) |

Repeats (64K): 2,666/169, 2,652/176, 2,669/173. The Dec 14 recheck reproduced
the baseline after the production model was unloaded/reloaded (two orders
run: default, then FORCE_MMVQ, then FORCE_MMVQ, then default).
With `load-mode=none`: 2,675/171, 2,662/173 (no change).

For reference, the previous model (GSQ-RCO IQ3_XXS + dflash2-cyber), same
preset shape, was measured only via llama-bench / small specbench before the
device fix — that setup was actually running on the iGPU (see §5).

### 4.2 llama-bench (no draft) — old GSQ-RCO IQ3_XXS, Vulkan1 vs ROCm0

`-ngl 99 -dev Vulkan1|ROCm0 -p N -n 32 -b 8192 -ub 512 -ctk q8_0 -ctv q8_0 -r 1/2`,
env hidden ROCm for Vulkan.

| context | Vulkan pp / tg | ROCm pp / tg |
|---:|---|---|
| 4K | 3,693 / 122.4 (3,762 / 117.4 earlier) | 3,000 / 77.4 (3,031/77.7, 3,055/73.5) |
| 64K | 2,509 / 105.0, 2,510 / 122.8 | 2,223 / 76.55, 2,222 / 76.57 |
| 128K | 1,971 / 115.5 | 1,731 / 76.4 |
| 512K | 1,136 / 122.5 | **SIGABRT** (core dumped, mid-run) |

Vulkan wins everywhere (pp ~1.13–1.23×, tg ~1.37–1.62×). ROCm is not viable
(and aborts at 512K).

Cold-cache note: first Vulkan run after `echo 3 > drop_caches` gave
1,168/1,175 pp and 81.7/95.9 tg (page-cache effect, converges to ~3,650 pp /
~122 tg warm at 4K).

### 4.3 Earlier small-prompt specbench (old cyber model, Vulkan1 only)

~198 tg at 256-token prompt, 67% draft acceptance (170/253, n_max=3);
n_max sweep: 3 → 67% (2.3 tok/round), 5 → 52% (1.8), 7 → 45% (1.5) — **3 is
optimal**.

---

## 5. Configuration experiments (measured)

| change | what happened | verdict |
|---|---|---|
| `device = Vulkan0,Vulkan1` (all presets before fix) | Vulkan0 = iGPU. Tiny prompt: pp 12.25 t/s (2,204.58 ms / 27 tok), eval 8.10 t/s; 64K: pp 57–73 t/s (`prev 8192: 111.53s/73.45`, `16384: 254.89s/64.28`, `143.78s/56.98`); VRAM R9700 12.2 GiB, 9070 XT idle | broken: 2/3 of model on iGPU |
| `device = Vulkan1,Vulkan2`, `tensor-split 2,1`, table still on GPU | table filled the 9070 XT (11.49 GiB), model on R9700 (22.65 GiB); 64K pp 2,490, tg **55.6**; short 421: pp 1,229, tg 65 | bad |
| `device = Vulkan1` (R9700 only) + `override-tensor per_layer_token_embd=CPU` | R9700 29.7 GiB, 9070 XT idle; 64K pp 2,666, tg 169–176 | **current best** |
| `device = Vulkan1,Vulkan2` ts 2,1 + table CPU | R9700 21.5 GiB + 9070 XT 10.2 GiB; 64K pp 2,106, tg **52**; 421: pp 1,244, tg 63 | 3× slower decode |
| `kv-offload = 0` (KV in host RAM) | R9700 23.9 GiB; 64K pp 835, tg **15**; 421: pp 657, tg 18; draft 93/102 | 11× slower decode |
| `load-mode = none` | 64K 2,675/171, 2,662/173 vs 2,666/169 — no change; RSS stayed 0.8 GiB (PLE tensor is `TENSOR_READ_LAZY`) | no effect; the knob for this table is `lazy-mode` |
| `-ub 2048 -b 16384` (manual srv, ctx 65536, par 1) | vs `-b 8192 -ub 512`: pp 2,770–2,790 vs 2,559 (+8–9%), tg 154–173 vs 128 | small win; upstream #21043 saw +29% on another model |
| `GGML_VK_FORCE_MMVQ=1` (env, no rebuild), served 64K | **tg 191–213 vs 172–173 (+11–23%), pp unchanged, draft 95/95** — **but output is garbage** (`"1000000…"` vs coherent baseline) | **REJECT — corrupts output**, see §10 |
| `GGML_VK_FORCE_MMVQ=1`, `test-backend-ops` shapes | q8_0 n=4: 4.3–4.5 → 6.1–6.6 TF (hot cache); LM head 3.48 → 4.17 TF; MoE down k=512 1.52 → 1.92 TF; gate/up 3.92 → 3.57 TF | numbers only; invalid path (see §10) |
| cold cache vs warm | cold: 1,168 pp / 81.7 tg vs warm 3,650 / 122 (4K) | ignore cold runs |

Not tried yet: `lazy-mode = off`, `rm_kq = 1`, PCIe ASPM = performance,
`--ubatch-size 2048` in the production preset.

---

## 6. `test-backend-ops perf` — op-level ceilings on the R9700

Built from the fork (`orbit/kernel-profiling-shell`) into
`/tmp/llama-cpp-prof`, Vulkan1 only (`GGML_VK_VISIBLE_DEVICES=1`), production
model unloaded. Our exact model shapes were added to the perf list (local,
uncommitted, `tests/test-backend-ops.cpp`).

### 6.1 q8_0 dense matvecs (`type_b=f32`, n=4 verify batch)

| shape (m, n, k) | µs/run | MFLOP/run | TFLOPS | ≈ % of 640 GB/s |
|---|---:|---:|---:|---:|
| 12288, 4, 2048 | 47.65 | 201.33 | **4.23** | 88% |
| 8192, 4, 2048 | 31.50 | 134.22 | **4.26** | 88% |
| 2048, 4, 4096 | 15.72 | 67.11 | **4.27** | 89% |
| 248320, 4, 2048 (LM head) | 1183.14 | 4070 | 3.44 | 71% |
| 512, 4, 2048 | 2.97 | 8.39 | 2.83 | 59% |
| 260, 4, 8192 | 6.42 | 17.04 | 2.66 | 55% |
| 2048, 4, 512 | 3.21 | 8.39 | 2.61 | 55% |
| 8192, 4, 256 | 6.65 | 16.78 | 2.52 | 52% |

(upstream built-in case q8_0 m=4096 n=4 k=14336: 115.48 µs, 469.76 MFLOP → 4.07
TFLOPS; the R9700's `m=4096 n=1..8 k=14336` is the upstream sweep.)

### 6.2 MoE `MUL_MAT_ID`

Our shapes (`iq4_xs, type_b=f32, n_mats=256, n_used=8, n=4`):

| shape | µs/run | MFLOP/run | TFLOPS | ≈ % BW |
|---|---:|---:|---:|---:|
| gate+up: m=512, k=2048 | 16.99 | 67.11 | **3.95** | ~41% |
| **down: m=2048, k=512** | 43.98 | 67.11 | **1.53** | ~16% |

Upstream qwen3-30b-a3b cases at n=4, for reference:

| case | µs/run | TFLOPS |
|---|---:|---:|
| iq4_xs n_mats=128 n_used=8 m=768 k=2048 | 27.66 | 3.64 |
| q8_0   n_mats=128 n_used=8 m=768 k=2048 | 39.46 | 2.55 |
| iq4_xs n_mats=32 n_used=4 m=1792 k=2048 | 27.39 | 4.29 |
| q8_0   n_mats=32 n_used=4 m=1792 k=2048 | 46.11 | 2.55 |

**Anomaly**: MoE *down* (k=512) is 2.6× slower than gate+up (k=2048) for the
same weight bytes — same short-k pattern as the dense q8_0 table.

---

## 7. In-model profile (`GGML_VK_PERF_LOGGER=1`)

8K prompt, n=4 verify graph, ctx 16384, parallel 1. Total graph **25,865 µs**
(absolute times inflated by the logger — tg 173→21; use shares only).

### 7.1 Group summary

| group | time | share |
|---|---:|---:|
| `MUL_MAT_VEC` q8_0 (dense) | 11.0 ms | **42%** |
| `MUL_MAT_ID` iq4_xs (MoE) | 4.9 ms | **19%** |
| other matmuls (bf16/f32) | 1.0 ms | 4% |
| elementwise / copy / norm | ~7.6 ms | **29%** |
| attention (FLASH_ATTN_EXT + GATED_DELTA_NET + LIGHTNING_INDEXER) | 1.4 ms | 5% |

### 7.2 Full breakdown (µs; count × avg = total, GFLOPS/s where reported)

```
MUL_MAT_VEC q8_0 m=12288 n=4 k=2048:    30 × 113.456 = 3403.68  (1774.06)
MUL_MAT_ID  iq4_xs m=512 n=8 k=2048 n_expert=256 batch=4: 80 × 31.986 = 2558.88 (2097.56)
MUL_MAT_ID  iq4_xs m=2048 n=8 k=512 n_expert=256 batch=4: 40 × 59.399 = 2375.96 (1128.69)
MUL_MAT_VEC q8_0 m=248320 n=4 k=2048:    1 × 2091.76 = 2091.76  (1944.53)
MUL_MAT_VEC q8_0 m=2048 n=4 k=4096:     40 × 36.032 = 1441.28   (1862.25)
MUL_MAT_VEC q8_0 m=260  n=4 k=8192:     80 × 14.318 = 1145.48   (1189.95)
MUL_MAT_VEC q8_0 m=8192 n=4 k=256:      80 × 14.089 = 1127.12   (1188.48)
GLU:                                    80 × 11.132 = 890.60
CONT:                                   53 × 16.247 = 861.12
MUL_MAT_VEC q8_0 m=512  n=4 k=2048:    100 × 6.878 = 687.80     (1219.33)
MUL_MAT_VEC q8_0 m=8192 n=4 k=2048:     11 × 62.196 = 684.16    (2157.44)
FLASH_ATTN_EXT dst(256,16,4,1) q(256,4,16,1) k(256,7936,2,1) v(256,7936,2,1) m(7936,4,1,1):
                                        10 × 68.428 = 684.28    (7600.6)
CPY:                                   181 × 3.377 = 611.28
SCALE:                                 153 × 3.836 = 587.04
GET_ROWS:                              144 × 3.443 = 495.80
RMS_NORM_MUL RMS_NORM(2048,4,4,1):      84 × 5.454 = 458.16
MUL_MAT_VEC f32 m=256 n=4 k=2048:       40 × 10.468 = 418.72   (400.581)
MUL:                                   103 × 3.839 = 395.44
MUL_MAT_VEC q8_0 m=2048 n=4 k=512:      40 × 9.286 = 371.44    (902.479)
GATED_DELTA_NET:                        30 × 12.324 = 369.72
LIGHTNING_INDEXER:                      10 × 33.912 = 339.12
ADD:                                    83 × 3.495 = 290.16
SILU:                                   82 × 3.418 = 280.28
HC_POST_SIGMOID_GATE SIGMOID:           80 × 3.076 = 246.08
RMS_NORM(128,16,4,1):                   60 × 3.778 = 226.72
MUL_MAT_VEC f32 m=64 n=4 k=2048:        30 × 6.845 = 205.36   (153.144)
SIGMOID:                                71 × 2.878 = 204.40
TOPK_MOE_EARLY_SOFTMAX_NORM SOFT_MAX:   40 × 5.026 = 201.04
CONCAT:                                 41 × 4.834 = 198.20
MULTI_ADD ADD:                          51 × 3.887 = 198.28
MUL_MAT_VEC f32 m=1 n=4 k=2048:         40 × 4.205 = 168.20
RMS_NORM_MUL RMS_NORM(128,32,4,1):      30 × 5.221 = 156.64
ROPE:                                   30 × 5.133 = 154.00
RMS_NORM_MUL_ROPE RMS_NORM(256,16,4,1): 10 × 15.168 = 151.68
SIGMOID_MUL SIGMOID:                    41 × 2.924 = 119.92
SET_ROWS:                               45 × 2.608 = 117.36
DSV4_HC_PRE:                            80 × 1.289 = 103.12
TOP_K_MASK:                             10 × 9.572 = 95.72
RMS_NORM_MUL RMS_NORM(128,2,1,1):       10 × 6.112 = 61.12
TOP_K K=512 (1984,4,1,1):               10 × 7.260 = 72.60
SSM_CONV_SILU SSM_CONV:                 30 × 2.417 = 72.52
SOFTPLUS_MUL SOFTPLUS:                  30 × 2.332 = 69.96
FILL:                                   30 × 1.405 = 42.16
RMS_NORM(256,2,4,1):                    10 × 3.452 = 34.52
RMS_NORM(128,4,4,1):                    10 × 3.108 = 31.08
IM2COL:                                  1 × 25.000 = 25.00
MUL_MAT f32 m=256 n=64 k=256:           10 × 2.580 = 25.80    (3245.05)
MUL_MAT f32 m=64 n=256 k=64:            10 × 2.520 = 25.20    (825.702)
MUL_MAT_VEC q8_0 m=2048 n=4 k=2048:      1 × 18.280 = 18.28
MUL_MAT_VEC bf16 m=128 n=4 k=2048:      10 × 7.640 = 76.40    (274.429)
MUL_MAT_VEC bf16 m=512 n=4 k=2048:      10 × 7.816 = 78.16    (1073)
MUL_MAT_VEC bf16 m=256 n=4 k=8192:       1 × 14.240 = 14.24
MUL_MAT_VEC bf16 m=8192 n=4 k=256:       1 × 11.920 = 11.92
MUL_MAT_VEC bf16 m=1 n=4 k=4 batch=8192: 1 × 35.760 = 35.76
MUL_MAT f32 m=64 n=32 k=64:             10 × 1.344 = 13.44
MUL_MAT_VEC f32 m=256 n=8 k=256:        10 × 1.380 = 13.80
SUM_ROWS:                                1 × 10.240 = 10.24
REPEAT:                                  2 × 4.380 = 8.76
ABS / CLAMP / SGN / SQRT:                1 each ~1.28 = 2.72 each
Total: 25,865 µs
```

Caveat: attention is only 5% at 8K — at 64K `FLASH_ATTN_EXT` (~0.68 ms here)
should grow ~8× to ≈5–6 ms (20%+ of the round); re-profile at 64K before
concluding. Raw log saved on the Mac: `/tmp/neptune-vk-perf.err` (120 KB).

---

## 8. Upstream / external references

### 8.1 llama.cpp PRs reviewed

| PR | finding | verdict |
|---|---|---|
| #32515 readahead (lazy tensors) | tested on R9700: no change | noise |
| #28118 on-device spec checkpoint | tested (11 sites OR'd) | noise |
| #33429 adaptive node selection (ANS) | 290 commits behind; `result_p` vs `dists` API | cannot port without rewrite |
| #34096 vulkan IQ1/IQ2 int-dot | fork already has `a3ac5576c`; tests were IQ3_XXS | N/A for IQ3; IQ1_M tensors in Unbound not in cm1 list |
| #34371 KV dequant+transpose Q5_1/Q5_0/Q4_1/IQ4_NL | we run q8_0 KV | N/A |
| #34629 HIP mma FA RDNA4 | ROCm-only (ROCm slower here) | N/A |
| #34646 scalar FA row cap (GCN, head>128) | head dim 64, RDNA4 not GCN | N/A |
| #34224 / #34635 / #33130 / #34577 MoE cache | `--moe-cache-mib` 0 (disabled), model fits VRAM | N/A |
| `vulkan: generated epilogue fusion` (open) | relevant to §7's 29% elementwise | worth watching/trying |
| #34371 note: "Q8_0 and Q4_0 already use fast dequant+transpose KV path" | | |

### 8.2 Citron (kazuho/citron) cross-check

- PLE gather read-ahead (`madvise(MADV_WILLNEED)` on exact rows) → llama.cpp
  already does it (`llama_prefetch_rows` in
  `llm_graph_input_qwen4exp_ple::set_input`, `can_prefetch` set because the
  tensor is lazy).
- PLE conv GPU fallback: not a bug — Vulkan `CONV_2D_DW` only f32/f16, weight
  is iq1_m → `resolve_fused_ops` disables it and uses im2col+mul_mat on GPU
  (correct, no per-token CPU fallback).
- Adaptive DFlash2 verify width: implemented `draft-dflash-adaptive` on a
  branch (controller `common_speculative_adaptive` wired into
  dflash/dflash2/dspark/lilicorr): works (acceptance 67→82% at n_min=1) but
  **throughput drops** (198 → 154 @n_min=1, 185 @n_min=2); reverted, branch
  deleted.
- DeltaNet accepted-row recompute: still open (deep).

### 8.3 Discussion #21043 — "RDNA4 Llama Experiments" (R9700, RADV, MoE 35B)

| finding | their number | our status |
|---|---|---|
| RADV vs AMDVLK | RADV +31% prefill; AMDVLK +3.7% MoE decode | RADV only |
| Mesa 25.3.6+ | +48% pp2048 on 35B MoE | we run Mesa 26.3.1 |
| `-ub 2048 -b 16384` | +29% pp2048 (3,074 vs 2,381) | measured +8–9% here (2,770–2,790 vs 2,559) |
| `rm_kq = 1` (`ggml-vulkan.cpp:3596`, was 2) | +1% RADV decode; +13% AMDVLK dense | ours is `rm_kq = 2`, not applied |
| PCIe ASPM = performance | +10.8% dense decode, ~0% 35B MoE | ASPM policy = default, not applied |
| FA ON | +3% prefill | on (auto) |
| q8_0 KV | −0.5% decode vs f16 | we use q8_0 |
| disable fusion | **−18.5%** MoE, −5.1% dense | never disable |
| `GGML_VK_DMMV_LARGE`, most `GGML_VK_*` envs | zero effect on RADV | — (env not in our tree) |
| MCLK must be 1258 MHz | — | confirmed 1258 |
| kernel 6.19 RADV decode regression (theory) | ~10% vs 6.17 | we are on 7.3.7 |

---

## 9. Tooling

- **Fork branch `orbit/kernel-profiling-shell`** (pushed) adds
  `devShells.profiling` to `flake.nix`: shaderc (glslc), glslang,
  spirv-tools, vulkan-headers/loader, vulkan-tools, vulkan-validation-layers,
  renderdoc, apitrace, strace, gdb, and on Linux: perf, umr, radeontop,
  nvtop, rocprofiler, roctracer, rocm-smi, rocminfo. On neptune:
  ```
  nix develop --no-write-lock-file \
    "git+https://github.com/YvanDaSilva/llama.cpp?ref=orbit/kernel-profiling-shell#profiling"
  ```
  (the flake has no committed lock — `--no-write-lock-file` needed for a git input)
- **`test-backend-ops`** built in `/tmp/llama-cpp-prof` on neptune:
  ```
  cmake -B build -G Ninja -DGGML_VULKAN=ON -DLLAMA_BUILD_TESTS=ON \
        -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF
  cmake --build build --target test-backend-ops -j 16
  GGML_VK_VISIBLE_DEVICES=1 ./build/bin/test-backend-ops perf -o MUL_MAT -p "<regex>"
  ```
  Local perf-list extension in `tests/test-backend-ops.cpp` (our q8_0 shapes +
  2 MoE iq4_xs shapes) is uncommitted.
- **In-tree env knobs** (ggml-vulkan): `GGML_VK_PERF_LOGGER`
  (`_FREQUENCY`, `_CONCURRENT`), `GGML_VK_PIPELINE_STATS`,
  `GGML_VK_MEMORY_LOGGER`, `GGML_VK_SYNC_LOGGER`, `GGML_VK_DEBUG_MARKERS`,
  `GGML_VK_SERIALIZE_SUBMISSIONS`, `GGML_VK_VISIBLE_DEVICES`, ~40
  `GGML_VK_DISABLE_*` / `FORCE_*` / `MAX_*` toggles.
- **Mesa/RADV**: `RADV_DEBUG=asm|shaders`, `MESA_SHADER_CACHE_*`.
- **Manual profiling server** (pattern used): unload via
  `POST :8000/models/unload {"model": …}`, then `systemd-run --unit=… --collect
  --property=StandardError=file:/tmp/x.err --setenv=… llama-server --port 8099
  …`, send a prompt to `/v1/completions`, read the log. Production reloads by
  sending any small request to :8000.
- **Gotcha**: `pkill -f "port 8099"` in an ssh one-liner kills the ssh shell
  itself (pattern matches own cmdline) — use `systemctl stop <unit>` / `[9]`
  regex trick.
- **`orbitctl ai restart neptune llama-server -y`** can leave the old router
  holding :8000; the new spawn fails "couldn't bind HTTP server socket" and
  restarts forever. Check `ss -ltnp | grep :8000`, kill -9 the old pid; the
  supervisor respawns within ~15 s.
- Useful host facts: `/sys/class/drm/card*/device/mem_info_vram_used`,
  `pp_dpm_mclk`, `/proc/sys/kernel/perf_event_paranoid`, `lspci -tv`.

---

## 10. Follow-up (Dec 14): MMVQ experiment, corruption, short-k code anatomy

### 10.1 Why the MMVQ test happened

Reading `ggml_vk_should_use_mmvq()` (`ggml-vulkan.cpp:7946`, fork has
`mmvq_mode` = 0/-1/1 from `GGML_VK_DISABLE_MMVQ` / `GGML_VK_FORCE_MMVQ` at
6040–6044, and `MMVQ_MAX_DECODE_LIKE_N = 8` at 7943):

- `n` (src1->ne[1]) > 8 → always MMVQ. At draft verify batch n = 4 (≤ 8),
  per-vendor heuristics decide.
- AMD branch: **`k < 2048` → false**; `Q8_0` → true only on `AMD_GCN`
  (`device->architecture == AMD_GCN`), false on RDNA3/4; `IQ4_XS` is not a
  k-quant → falls to `default: return !is_k_quant || k >= 4096` → true.
- Net effect on RDNA4 decode (n=4): **q8_0 always the plain dequant path**,
  MoE gate+up (iq4_xs, k=2048) uses q8_1 MMVQ, **MoE down (k=512) does not**.

So the short-k anomaly and the `k < 2048` gate coincide — worth testing with
the existing env knob.

### 10.2 MMVQ A/B — faster, but corrupt output (rejected)

End-to-end on the production model, 64K prompt, ctx 65536, parallel 1
(`GGML_VK_FORCE_MMVQ=1` only difference):

| run | prefill tok/s | decode tok/s | draft | output |
|---|---:|---:|---|---|
| base (default) | 2,563.9 | 172.5 | 91/105 | coherent |
| mmvq (=1) | 2,541.4 | 191.4 | 95/95 | **garbage** (`"1000000…"`) |
| mmvq2 (=1) | 2,550.9 | 213.5 | 95/95 | **garbage** (`"1000000…"`) |
| base2 (default) | 2,544.5 | 173.3 | 91/105 | coherent |

Order didn't matter (base→mmvq→mmvq→base reproduced exactly). The 95/95
"acceptance" is just the degenerate repetition matching everything.

Op-level (`test-backend-ops`, hot cache, n=4):

| shape | default µs / TF | FORCE_MMVQ µs / TF | DISABLE_MMVQ µs / TF |
|---|---:|---:|---:|
| q8_0 m=4096 k=14336 | 109.33 / 4.30 | 76.81 / 6.12 | — |
| q8_0 m=12288 k=2048 | 45.17 / 4.46 | 32.15 / 6.26 | — |
| q8_0 m=8192 k=2048 | 30.37 / 4.42 | 22.06 / 6.08 | — |
| q8_0 m=2048 k=4096 | 16.34 / 4.11 | 10.19 / 6.58 | — |
| q8_0 m=248320 k=2048 (LM head, cache-free) | 1167.72 / 3.48 | 975.06 / 4.17 | — |
| q8_0 m=512 k=2048 | 2.83 / 2.96 | 2.05 / 4.10 | — |
| q8_0 m=260 k=8192 | 6.67 / 2.55 | 4.19 / 4.06 | — |
| q8_0 m=2048 k=512 | 3.20 / 2.62 | 3.22 / 2.60 | — |
| q8_0 m=8192 k=256 | 6.64 / 2.53 | 5.86 / 2.87 | — |
| iq4_xs MoE m=512 k=2048 | 17.11 / 3.92 | 18.79 / 3.57 | 21.48 / 3.12 |
| iq4_xs MoE m=2048 k=512 | 44.01 / 1.52 | 34.91 / 1.92 | 45.65 / 1.47 |

Note the q8_0 hot-cache shapes exceed what 640 GB/s allows (6+ TF) — small
working sets stay in cache; only LM head (≈540 MB) is a fair BW probe.

**Verdict: do not enable MMVQ on RDNA4; the q8_1/int-dot path produces wrong
results for this model (q8_0 and/or iq4_xs).** A latent bug worth reporting
upstream, but not a tuning lever. Keep the heuristic as is.

### 10.3 Short-k code anatomy (for whoever fixes it properly)

- `mul_mat_vec_iq4_xs.comp`: `itid = tid % 8` picks one of the 8 sub-blocks of
  a 256-element superblock; `ix = tid / 8` selects which block of the row the
  lane group handles; `blocks_per_wg = gl_WorkGroupSize.x / 8`;
  `for (i = ix; i < num_blocks_per_row; i += blocks_per_wg)`.
  For k=512 `num_blocks_per_row = 2`, so with a 32-wide workgroup (4 groups)
  half the lanes never enter the loop and contribute 0 to the reduction
  (k=256 leaves 3/4 idle). Reduction (`subgroupAdd`) still runs over all lanes.
- Dispatch knobs: `rm_stdq = 1`, `rm_kq = 2`, `rm_iq = 2*rm_kq = 4`,
  `rm_id = 4` on RDNA3/4, `rm_stdq_int = 1`, `rm_kq_int = 1`,
  `rm_iq_int(i) = 8/4`; `DMMV_WG_SIZE_LARGE` heuristic is NVIDIA/Intel only.
- `ggml_vk_use_mul_mat_vec_id`: `ids->ne[1] <= 8` → decode path; prefill uses
  `mul_mat_id` matmul.
- Real fix needs a shader/dispatch change for short k (smaller WG with shmem
  reduction, or map idle lanes onto extra rows), not a config toggle. Ceiling:
  MoE down is ~9% of the decode round, dense k≤512 ops ~1.5% more → a few %
  decode for a medium-size change. Deprioritize vs elementwise/fusion.

### 10.4 MTP drafter test (rejected)

Flag-only swap on the same model: `--spec-type draft-mtp`, no `--model-draft`
(the MTP draft context shares target weights, `LLAMA_CONTEXT_TYPE_MTP`;
nextn head `blk.40.nextn.*` lives in shard 1). 64K prompt, ctx 65536 par 1:

| drafter | prefill tok/s | decode tok/s | draft |
|---|---:|---:|---|
| DFlash2 (baseline) | 2,544–2,564 | **172.5–173.3** | 91/105 (87%) |
| **MTP (`draft-mtp`)** | 2,533.8 | **146.3** | 94/98 (96%) |

MTP accepts more (96%) but is 18% slower per round: each draft step runs the
nextn layer + the 248320×2048 LM head. **Keep DFlash2.**

### 10.5 64K profile — attention is NOT the bottleneck

`GGML_VK_PERF_LOGGER=1 GGML_VK_PERF_LOGGER_FREQUENCY=1` at 64K prompt
(64,891 tok, ctx 65536). Block 269 (target decode graph, k=65024 KV,
`prof64k-decoder-block.txt`, total 14,800.5 µs):

| group | µs | share |
|---|---:|---:|
| `MUL_MAT_VEC` q8_0 dense | 5,114 | 35% |
| `MUL_MAT_ID` iq4_xs (MoE) | 2,412 | 16% |
| elementwise / copy / norm (GLU, CONT, CPY, SCALE, RMS_NORM, ADD, …) | ~5,036 | ~34% |
| `FLASH_ATTN_EXT` (10 × 58.96 µs, k=65024, head 64, 2 KV) | 590 | **4%** |
| `LIGHTNING_INDEXER` | 638 | 4% |
| `GATED_DELTA_NET` | 197 | 1% |
| other matmuls (f32/bf16) | ~800 | 5% |

KV read per decode round at 64K = 10 layers × 2 heads × 64 × 2 × 1.0625 B ×
65024 ≈ 176 MB → 0.3 ms at peak; measured FA 0.59 ms. q8_0 KV + tiny head
count make attention cheap even at 64K; it only becomes large near 512K
(~8× → ~5 ms). **Re-profile not needed; fusion/elementwise is the target.**

### 10.6 -ub 2048 in production: VRAM does not fit

At production shape (ctx 524288, parallel 2, q8_0 KV), 64K-par1 numbers said
+8–9% prefill for ub 2048, but the 31.9 GiB card is at 29.8 GiB with ub 512:

| ubatch | VRAM used / total | free |
|---|---:|---:|
| 512 (production) | 31.96 / 34.21 GB | ~2.2 GiB |
| 1024 (+ `--kv-unified`) | 33.57 / 34.21 GB | 643 MiB |
| 2048 (no `--kv-unified`) | 34.04 / 34.21 GB | **165 MiB** |

- Loads, but 165 MiB headroom is not safe (mmproj/vision, fragmentation).
- Decision: **keep ub 512**; ub 1024 (643 MiB free) not worth ~4–5% prefill.
- Possible future: shrink `--spec-draft-ctx-size` (draft currently inherits the
  512K target ctx) to free ~0.7 GB, then reconsider ub 2048.
- PCIe ASPM: runtime `performance` set (persists until reboot); the nix-conf
  kernel param commit was reverted — negligible for this 35B MoE, not worth a
  deploy. `rm_kq=1` still pending the next llama.cpp rebuild.

### 10.7 Prefill probe: dense GEMM is fast, MoE prefill is the gap

`test-backend-ops perf`, R9700, q8_0 type_b=f32, n=512/2048 (prefill):

| shape (m, n, k) | µs/run | TFLOPS |
|---|---:|---:|
| 12288, 512, 2048 | 384.70 | 66.99 |
| 12288, 2048, 2048 | 1498.81 | 68.77 |
| 2048, 512, 4096 | 134.05 | 64.08 |
| 248320, 512, 2048 (LM head) | 7305.34 | 71.29 |
| 4096, 512, 14336 (upstream case) | 865.75 | 69.45 |
| **iq4_xs MUL_MAT_ID m=512 n=512 k=2048** (gate+up) | 529.13 | **16.23** |
| **iq4_xs MUL_MAT_ID m=2048 n=512 k=512** (down) | 696.88 | **12.33** |

Dense prefill hits **64–71 TFLOPS** (~70–75% of the 95.7 fp16-vector peak; 37% of
191.4 matrix) — the prefill kernel path is fine. Whole-model prefill is only
~15 TFLOPS effective **because MoE prefill (`MUL_MAT_ID` iq4_xs at n=512) runs at
12–16 TFLOPS**, 4–5× below dense. That is the prefill lever (bigger than
decode fusion in expected gain, but it is a matmul-id shader path question —
coopmat/fp16 dot support for quantized `MUL_MAT_ID`).

Deploy blocker diagnosed (not caused by our changes): after the `nix fmt` pass
(commit `3b82e57`), `nix flake check` next builds host toplevels via deployChecks;
neptune has jovian Steam (32-bit) so the closure needs an **i686-linux** builder,
and the Mac's only remote builder (neptune) advertises x86_64-linux only. Fix:
either `nix.settings.extra-platforms = [ "i686-linux" ]` on the builder, or run
`deploy` from a Linux host, or bypass with nixos-rebuild.

### 10.8 MoE prefill shader probe (coopmat1 path)

Device: RADV GFX1201, warp 64, fp16 dot2, int dot, `KHR_coopmat_m1`.

- **coopmat1 is really in use**: `GGML_VK_DISABLE_COOPMAT=1` → iq4_xs
  MUL_MAT_ID 16.4 → 6.9 TF, q8_0 dense 57 → 28.6 TF.
- Selected pipelines (`GGML_VK_PIPELINE_STATS=matmul`):
  `matmul_id_subgroup_iq4_xs_q8_1_1` (tile 1 = 64×64, BN=64),
  `matmul_q8_0_q8_1_2` dense (tile 2 = 128×128).
- Test MUL_MAT_ID shape = real MoE prefill: 8 used / 256 experts → tokens per
  expert = n×8/256. At n=512 that is **16 tokens/expert**; the tile selector is
  given `nei1` = total tokens (512), not per-expert, so it picks BN=64 (16/64
  slots used).
- Patch tried: pass `n_eff = ceil(nei0*nei1/n_as)` to the id selector → tile 0
  (32×32) chosen. Result: gate+up **16.4 → 13.3 TF (worse)**, down 12.3 → 13.5 TF.
  Reverted — naive tile switch not a win.
- Confirming the small-N story: same gate+up shape at n=2048 (64 tokens/expert =
  BN=64) → **23.5 TF** (+45% over n=512's 16.2).
- Remaining 3× gap dense q8_0 (57–67 TF) vs dense iq4_xs (19.4 TF): the cm1
  `block_a_to_shmem` for IQ4_XS unpacks every 32-bit word with 8 scalar table
  lookups (`cm1_kvalues[...]`) + 2 pack32; q8_0 just loads. Narrow-N tiles
  (`add_narrow_n_cm1`) are explicitly skipped for `mul_mat_id`
  (`create_mm_pipelines`: `tc.narrow_n_max != 0 && key.mul_mat_id`).

Next shader tasks: (a) faster IQ4_XS→i8 unpack in cm1 (`mul_mmq_cm1_funcs.glsl`),
(b) narrow-N tiles for MUL_MAT_ID (~16 tokens/expert).

### 10.9 Correction: no iq4_xs penalty; MoE gap is tokens-per-expert

Cross-shape check (same shape, same cm1 path):

| shape | q8_0 dense | iq4_xs dense |
|---|---:|---:|
| m=512, n=512, k=2048 | 19.51 TF | 19.42 TF |
| m=12288, n=512, k=2048 | 57–67 TF | 57.80 TF |

The earlier "iq4_xs is 3.5× slower than q8_0" (§10.8) was a **shape artifact**: we
compared iq4_xs at m=512 against q8_0 at m=12288. The cm1 path handles iq4_xs
at the same rate as q8_0; the drop at m=512 is grid/tile quantisation (m=512
n=512 → only 16 large tiles on 64 CUs).

Tried: register-only bit-packed LUT replacing the shared-memory `cm1_kvalues`
lookup in `mul_mmq_cm1_funcs.glsl` (4×u32 constants, select+shift+sign-extend).
Result: **worse** — dense iq4_xs 19.4 → 17.8 TF, MUL_MAT_ID 16.4 → 11.3 TF.
Reverted. The shared LUT is not the bottleneck.

MoE prefill summary: with 8 used / 256 experts, tokens per expert = n×8/256
(16 at n=512, 64 at n=2048). At 16 tok/expert the arithmetic intensity is
~60 FLOP/B (BW ceiling ~38 TF) and MUL_MAT_ID gets 16.2 TF (42% of that); at
64 tok/expert it gets 23.5 TF. So the MoE gap is dominated by per-expert token
count / tile-N utilisation, not by quant dequant. Narrow-N tiles for
`mul_mat_id` (`tc.narrow_n_max` currently skipped when `key.mul_mat_id`)
remains the concrete shader lever; `-ub` increase (tokens/expert) is the
config lever (VRAM-limited).

---

## 11. Open threads

1. **Short-k kernels** — root cause is lane under-utilization in
   `mul_mat_vec_iq4_xs.comp` for k < workgroup_blocks*256 (see §10.3). MoE
   down (k=512) 1.52 TF vs gate+up (k=2048) 3.92 TF. Needs a kernel/dispatch
   change; expect a few % decode, not the 2.6× microbench ratio.
   **Do NOT reach for `GGML_VK_FORCE_MMVQ`** — it is fast but corrupts output
   (§10.2).
2. **~29% elementwise/copy overhead** in the decode graph — GLU/CONT/CPY/SCALE/
   RMS_NORM/… ; fusion target (upstream epilogue-fusion PR, fork
   `resolve_fused_ops`).
3. ~~Re-profile at 64K~~ — done (§10.5): attention ~4% FA + ~5% indexer/delta;
   elementwise ~34% is the target. Sync/fusion work is the next lever.
4. Cheap config wins not yet applied: `-ub 2048 -b 16384` (+8–9% prefill
   measured), `rm_kq = 1` (+1%), PCIe ASPM=performance, `lazy-mode = off` test.
5. `q4_0` KV would halve the 5.4 GiB KV and the per-token KV read at 64K
   (~0.7 GB/token) — but a corrupt q4_0 KV was reported on qwen2 on this
   stack; needs a quality check on qwen4exp first.
6. Model has a built-in MTP head (`nextn_predict_layers=1`, `blk.40.nextn.*`)
   unused with dflash — `spec-type = draft-mtp` (or `-adaptive`) is an
   untested alternative drafter path for this model.
7. 9070 XT is idle; 2-GPU split measured 3× slower; no P2P possible. Leave it
   free.

---

## 12. Repo / commit state

- **llama.cpp fork** — branch `orbit/kernel-profiling-shell` @ `6711315`
  (pushed; adds `devShells.profiling`). `testing-t3-resync` @ `058b082e6`
  (the deployed build) unchanged. Working tree has uncommitted:
  `HOMELAB-RDNA4-PERF.md` (this file) and `tests/test-backend-ops.cpp`
  (perf-list additions).
- **nix-conf** (`main`, pushed) — `unxtra/cfgs/llama-presets.ini`:
  - `48888e9` add `[Qwen4-35B-A3B-Unbound-IQ4_XS-dflash2]` (dflash2) as boot default
  - `266b60b` device order fix: `Vulkan0,Vulkan1` was iGPU+R9700 → `Vulkan1,Vulkan2`
  - `19c75ae` Unbound: table to CPU (`override-tensor`), single R9700 (`Vulkan1`)
  - `e2097f1` load-mode = none (measured no-op)
  - `af7bda7` 2-GPU split attempt · `3229480` revert (3× slower)
  - `a66f485` kv-offload=0 attempt · `7000d4a` revert (11× slower)
  - `2796ec7` macbook: homebrew out of nix-darwin, brew shellenv in zsh
  - earlier: `2e9591b` (apps-gitops) SignalR handshake timeouts for sonarr/radarr/lidarr
- **orbitstack** — `orbitd: Restart=always` merged (PR #23), deployed on
  neptune/saturn/jupiter.
- **hosts** — all running `ph37m90a3z92fkz06n3fn6iv37ka14gp-llama-cpp-1.1.0`;
  neptune route :8000 healthy, model loaded (`Qwen4-35B-A3B-Unbound-IQ4_XS-dflash2`).
