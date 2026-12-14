# HOMELAB-FORK.md - fork notes for the homelab cluster

Documentation of why this fork exists, what it carries on top of upstream,
which branch our infrastructure pins, and what must be re-applied on every
upstream merge. Written 2026-10-02. No build impact (the fork is consumed as a
nix source with `flake = false`, so extra markdown is ignored).

## Why this fork exists

The cluster runs three hosts with AMD GPUs (Vulkan backend) and splits a single
model across them with llama.cpp's RPC layer split. On top of that we use
speculative decoding (MTP and DFlash2) over that RPC split, and very long
contexts (up to 1M with the KV cache in host RAM).

Several upstream PRs we depend on were unmerged, and some of them are
CUDA-first and never exercised the RPC backend. This fork carries those PRs
plus a small set of our own patches. Fork commits are authored with the
`homelab-builder <homelab-builder@localhost>` identity.

## Branches

Updated 2026-12-05. One unified line now; the old ones are retired.

| branch | head | date | what it is |
|---|---|---|---|
| `master` | fast-forwarded to upstream master | 2026-12-05 | plain upstream mirror, no custom work |
| `testing-t3-resync` | merge of upstream 40bf3642b into the resync line | 2026-12-05 | **the unified line the cluster pins and builds** |

Retired branches (their content is either in `testing-t3-resync`'s lineage or
superseded; deleted 2026-12-05): `testing-20260820` and `testing-rebase` (the
two original lines `testing-t3` was rebuilt from), `testing-t3` and `t3-full`
(the Nov 18 merge line, identical tips; it held the expert cache and prefetch,
see below), and `t3-merge` (working branch of that merge). The local branch
`resync-2026-11-28` was the same commit as `testing-t3-resync` before this
merge.

History: `testing-t3` was a rebuilt line, `t3-full` was the working branch of
its upstream merge and then pushed as `testing-t3` (the two names shared one
tip, `bd4f6669e`). The 2026-11 resync rebased the patch set onto upstream
`8e23278c7` (2026-11-27) as `testing-t3-resync`, squashing the fork work; the
rebase never carried the expert cache and prefetch (see Retired features).
Old commit ids such as the draft pin `0d1078370` and the fit reserve
`1f846f8` are therefore not ancestors of the pinned rev; that is expected and
does not mean the changes are missing.

## What our infrastructure pins

- nix flake input `llama-cpp-fork`:
  `git+https://github.com/YvanDaSilva/llama.cpp?ref=testing-t3-resync` with
  `flake = false`, pinned to the exact rev of the current tip in
  `flake.lock` (`locked.ref = "testing-t3-resync"`). The rev is bumped on
  every resync; the GitHub URL and the ref pin are deliberate. Remote builders
  fetch the source over the network, and an unpinned ref hits the GitHub API
  rate limit.
- The package is built as `pkgs.llama-cpp.override { src = inputs.llama-cpp-fork, ... }`
  in `cfgs/services/local-ai.nix`, with the same Vulkan and RPC flags as the
  nixpkgs build, plus a postInstall that symlinks `llama-cli` to `llama`,
  installs `include/llama.h`, and renames `bin/ggml-rpc-server` to
  `bin/llama-rpc-server`. The package version stays numeric because it feeds
  the `LLAMA_BUILD_NUMBER` integer literal.
- Every host in the cluster, plus the orbitd-supervised llama service, inherits
  this package. There is no per-host override.
- The GitHub URL and the rev pin are deliberate. Remote builders fetch the
  source over the network, and an unpinned ref hits the GitHub API rate limit.

## Upstream PRs carried

Cherry-picked 2026-08-20 onto the first testing line; re-applied on every
resync. Status as of 2026-12-05:

| PR | what it fixes | status |
|---|---|---|
| 26617 | rollback telescope for recurrent models (new files only) | still carried, not merged upstream |
| 26933 | RPC GET_ROWS out-of-bounds fix | still carried, not merged upstream |
| 26291 | RPC parallel tensor hashing | still carried, not merged upstream |
| 25666 | vulkan: MMVQ off for AMD speculative decode | still carried, not merged upstream |
| 27210 | adaptive MTP depth | still carried, not merged upstream |
| 27173 | draft performance +10% (conflict in `common/speculative.cpp`, resolved by keeping both blocks) | still carried, not merged upstream |
| 27342 | DFlash2 support | **merged upstream** (#27816); our copy retired with the 2026-12-05 resync |
| 18626 | RPC event and async backend APIs | **merged upstream**; our cherry-pick retired with the 2026-11 resync |

Carried 2026-12-10 for the Qwen4-35B-A3B run (all still open upstream, all
picked with `-x`, all compile-verified: 46 markers, Metal+RPC build locally,
Vulkan+RPC build on neptune):

| PR | what it does |
|---|---|
| 33527 | rpc-server expert cache for MoE experts in CPU memory (the RPC-side version of the retired fork feature). Carried with a fork patch: `vendors/hip.h` was missing the `cudaHostAllocDefault` mapping, so the ROCm build failed to compile |
| 34153 | scalar flash_attn for discrete AMD RDNA |
| 34011 | vulkan: reuse recorded command buffers for repeated graphs |

Evaluated and deliberately not carried on 2026-12-10:

- 32395/32529/32919 (cm1 int8 MMQ AMD compiler gap, 3-part series): part 1
  conflicts in 34 hunks against the newer cm1 shaders; the series is k-quant
  prompt-processing tuning, not the i-quant builds we run. Revisit when the
  author rebases.
- 28117 (draft KV cache placement): already carried since 2026-08-31.
- The Qwen4 GGUFs themselves (ISTA-DASLab GSQ-RCO builds) need no fork work:
  the header says `qwen4exp` (#33626 is in), every quant type in the
  allocations has Vulkan pipelines, and `--ple` handles the n-gram table.

Deliberately skipped: 27140 and 27368 (CUDA only), 22970 (vulkan K-quant
matmul, unmergeable), 25051 (vulkan tensor parallelism, experimental and
intra-node only, we keep the RPC layer split), 22569 (paged KV draft), 21097
(closed), 22140 (the yarn context cap, closed as not planned, so the
override-kv workaround stands).

## Our own patches

These are maintained by hand and must be re-checked after every upstream merge.

1. **RPC transport IPv6 and dual-stack** - `ggml/src/ggml-rpc/transport.cpp`.
   `connect()` now uses `getaddrinfo` with `AF_UNSPEC` and iterates results,
   where it previously used `AF_INET` plus `gethostbyname`. `create_server()`
   uses `getaddrinfo` with `AI_PASSIVE` and sets `IPV6_V6ONLY` to 0 so one
   listener accepts IPv4 and IPv6. Reason: mDNS resolves IPv6 first here, and
   the old v4-only resolver could not use the ULA addresses.
2. **Bracketed IPv6 endpoints** - `ggml/src/ggml-rpc/ggml-rpc.cpp`,
   `parse_endpoint()`. Accepts the bracket form such as
   `[fd1b:178:2::17]:50052` in addition to plain `host:port`. Reason: the RPC
   server built `:::50052` from host `::`, the naive split on the first colon
   produced an empty host, and rpc-server exited into a systemd restart loop.
3. **RPC connect retry at boot** - `ggml/src/ggml-rpc/ggml-rpc.cpp`,
   `rpc_dispatcher::start()`. Env knobs `GGML_RPC_RETRY` (max attempts, default
   6) and `GGML_RPC_RETRY_DELAY_MS` (default 2000 ms). Reason: workers come up
   after the server at boot, and a single failed connect left the server
   degraded forever with no reconnect path. This covers connect time only. A
   worker that dies mid-inference still aborts the process, see open items.
4. **Draft model pinned to the main device** - `common/speculative.cpp`. The
   external draft (DFlash2, Eagle3, MTP) was split across all fit devices
   including the RPC workers, and its first graph dispatch aborted with
   "Remote RPC server crashed or returned malformed response". The fix fills a
   2-element NULL-terminated array and assigns it to
   `llama_model_params.devices`, so only the target model is split across the
   workers and the draft stays local. The array must outlive the model load, so
   it lives in branch scope. History: the first attempt patched
   `llama_context_params.devices`, which does not exist, and was corrected the
   same day.
5. **Fit fallback for the draft** - `common/fit.cpp`, `add_extra_memory()`.
   Upstream catches a failed measure of the extra model and fits the main model
   alone. Our dflash and dspark architectures cannot produce a standalone
   context (they require `ctx_other`), so the measure always fails, the main
   model filled the card, and the pinned draft ran out of memory. The fix
   reserves the draft file size plus a 1 GiB margin on the main device when the
   measure fails.

## Retired fork features

The expert LRU cache (`src/llama-moecache.*`, GPU-resident LRU slots for
host-offloaded expert weights) and `--prefetch-experts-slots` (lookahead H2D
prefetch) were retired with the 2026-12-05 resync. Upstream's MoE cache
(`src/llama-moe-cache.*`, `docs/moe-cache.md`, `--moe-cache-mib` and
`--moe-cache-cpu-share`) supersedes both: it keeps the most-used host experts
in device memory for small batches, adds an in-graph fast path on CUDA, a
CPU-share mode, direct-I/O pipelined reads for models larger than RAM, and
`scripts/moe-cache-tune.py`. The cache itself is backend-agnostic, so it runs
on our Vulkan hosts; only the CUDA in-graph fast path is missing there. If a
host regresses on host-offloaded MoE decode, evaluate `--moe-cache-mib`
against the old measured numbers before considering a port back.

## Deliberate upstream revert (now moot)

`ac8c1c5` (2026-09-09) reverted upstream `cdfe700` "llama : add KV eviction
telemetry, validation hardening, and a 15-case test suite". The reason for
that revert was never recorded; it is a known documentation gap.

**As of 2026-12-05 the telemetry code no longer exists upstream** (verified:
no `attn_cache_evict_size`, no `tests/test-kv-evict.cpp` in upstream master),
so there is nothing left to re-apply. The marker in
`scripts/verify-custom-patches.sh` stays as a tripwire.

## Patch verification

`scripts/verify-custom-patches.sh` greps one marker per patch (46 markers).
Run it after every upstream merge; it exits non-zero when a conflict
resolution dropped part of a patch. Where upstream added its own matching
text, the marker is a `check_min` (only a decrease fails).

## Resync procedure when upstream drifts

1. Work on `testing-t3-resync` (or a branch off it; the 2026-12-05 merge used
   `t3-unified` and fast-forwarded the pinned branch to it).
2. `git fetch upstream` and merge `upstream/master`.
3. Expect conflicts in: `ggml/src/ggml-backend-meta.cpp` (fork's meta plan
   cache and the source-free-generator MIRRORED fix on top of upstream's
   split-state rework), `src/llama-context.cpp` (fork's `sched_active` and
   reserve estimates), `common/speculative.cpp` (keep both blocks),
   `ggml/src/ggml-vulkan/ggml-vulkan.cpp` (fork's `is_k_quant` gate next to
   upstream's new vendor heuristics), and the server files.
4. `bash scripts/verify-custom-patches.sh` until every marker passes.
5. Build for Vulkan and RPC, deploy the server first and the workers second,
   then verify the three-host layer split.
6. Bump the nix pin in both `flake.nix` and `flake.lock`, keeping the GitHub
   URL and the rev.
7. Record the outcome in this file.

### Resync 2026-12-05

Merged upstream 40bf3642b (327 commits since 8e23278c7) into the resync line
as `t3-unified`. Five conflicted files, all resolved. One real merge fallout
fixed: `build_attn_mha` lost its `kq_b` parameter and gained
`bias`/`bias_idxs`/`v_mla`; the qwen35 chained-MTP call site was remapped.
DFlash2 and the RPC async backend are upstream now; the expert cache and
prefetch are retired in favour of upstream's moe cache. Verified locally:
all 46 markers pass, and llama-server / llama-cli / ggml-rpc-server plus the
fork tests (test-speculative-adaptive, test_telescope, test-arg-parser,
test-alloc) build and pass on macOS (Metal + RPC). The Vulkan compile is
validated on the cluster at deploy time.

### Resync 2026-12-14 (rebase onto upstream ca230f755e)

Rebased the 31 fork commits onto upstream master `ca230f755e` (2026-12-14)
and cherry-picked the unmerged PR 33830 series (`vulkan: add native fp8
matmul support`, 29 commits after skipping its internal merge). Conflicts and
resolutions:

- `tests/CMakeLists.txt`: kept the fork's adaptive/telescope tests next to
  upstream's `test-quantize-target` label change.
- `ggml/src/ggml-cuda/ggml-cuda.cu`: upstream split the file; re-applied the
  #33527 `hot-expert-cache.cuh` include and the three proc-address entries in
  the new file.
- `ggml/src/ggml-vulkan/ggml-vulkan.cpp` (IQ1/IQ2 int-dot pick): upstream
  moved the sg_create_mmq lists into `create_mmq_int()`/`create_mmqid_int()`
  lambdas; appended the IQ1/IQ2 types there and re-applied the shmem/LUT/b_sums
  hunks.
- `vulkan-shaders-gen.cpp`: kept the `mmq_iq` types next to upstream's
  ungated condition.
- PR 33830 conflicts: new upstream `ggml_vk_top_k_rows` functions sit next to
  the PR's `ggml_vk_fp8_max_m_rows`; kept both. `fp8_dense_spec` vs `fp8_spec`
  in the cm2 tile table: kept `fp8_spec` with the PR's MAX_BK medium tile.
- Removed the ready-gate check from the command-buffer-reuse cleanup: upstream
  removed ready gates in #34027.
- `scripts/verify-custom-patches.sh`: `const_cast` count in llama-context.cpp
  is 3 (upstream #34256 added one).

Verified on neptune: full Vulkan build (llama-server, llama-cli,
test-backend-ops) links; all 46 patch markers pass. Not yet deployed: nix pin
still on the old rev.

## Open items and upstream work we are waiting on

- **RPC mid-run reconnect.** A worker dropping during inference still aborts the
  process through `RPC_STATUS_ASSERT`. Our planned phase 2 (mark the worker
  dead, reconnect, re-register tensors, where the server dedupes re-uploads
  with its tensor hash cache) is not implemented. Upstream's RPC overhaul
  #18626 is merged; re-check whether it covers mid-run reconnect before
  building our own.
- **KV in host RAM with MTP.** `--no-kv-offload` puts the KV cache in host RAM,
  but with MTP the draft KV is copied to VRAM on every draft step, which costs
  roughly 30 percent throughput. The upstream fix, PR 28117, is still open, so
  KV in RAM is used with plain models only.
- **Paged KV.** Does not exist upstream and not in this fork. Earlier attempts
  were closed (14070, 17579, 20026, 22569).
- **Flash-Next at very long context.** With the YaRN recipe the model loads at
  800k, but the HIP decoder runs out of memory because weights plus workspace
  exceed a fragmented 80 GB card. The comfortable single-card context is much
  lower.
- Upstream `3e08552` "Common : Fix for kv draft cache placement" (2026-08-31)
  is already in `testing-t3` through the merge, and it addresses part of the
  same draft placement problem that patch 4 works around.

## Measured behavior of this build

| model and setup | coherent context | speed |
|---|---|---|
| 27B dense, KV in VRAM | 524288 (ceiling) | 19.8 to 26.8 t/s |
| 27B dense, KV in host RAM | 1000000 | 7.25 t/s decode, about 70 t/s prompt |
| DavidAU MTP with draft-mtp | 524288 (draft accept 0.90) | 50 t/s at small context |
| 7B instruct 1M, q8_0 | 1000000 | 65 t/s |
| Ornith-1.5-35B-A3B | 262144 native | 74.6 t/s |
| Qwen4-35B-A3B GSQ-RCO IQ3_XXS, no spec | 524288 (n_ctx_train 1M) | 232 t/s prompt, 67.1 t/s decode |
| Qwen4-35B-A3B GSQ-RCO IQ3_XXS, draft-mtp | same | 91.0 t/s decode, accept 0.74 |
| Qwen4-35B-A3B GSQ-RCO IQ3_XXS, DFlash2 | same | 120.7 t/s decode, accept 0.80 |
| 27B distributed over three hosts | coherent | 22.1 t/s at small context |
| 7B instruct 1M, q4_0 | incoherent (1 of 6 cases) | decode speed identical to q8_0 |

The q4_0 case is the reason coherence checks are part of our probe harness.
Decode speed alone does not detect it.

A 300K context needle test retrieved 3 of 3 needles at 300,062 tokens, past the
262144 boundary that used to crash on the stale fork base.

## Harness note

The cluster exercises this build with `orbitctl ai eval`, which runs isolated
throwaway eval cells, a coherency battery, and JSONL baselines. That harness
does not modify the source in this repository.
