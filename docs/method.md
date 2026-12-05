# Jet-QSparse method and kernels

Jet-QSparse scores every cached key in NVFP4 at each decode step. It then reads values from the selected 128-token blocks.

Sections 1 and 4 describe the method and kernels synced from the TensorRT-LLM backend. The engine settings and paths
refer to the release snapshot at `3113ea4772` and its docs at `81a4035ea6` on
`main`. For the package API, see “Configuration fields” in `docs/integration.md`.
[TensorRT-Jet-QSParse](https://github.com/jet-ai-projects/TensorRT-Jet-QSParse)

- The reproduction kit covers Table 1 decode speed, KV-pool size, accuracy settings and calibration files.
  [`examples/jet_qsparse/README.md`](https://github.com/jet-ai-projects/TensorRT-Jet-QSParse/blob/81a4035ea6b23622b73cbc45271c7aa524c7c9ef/examples/jet_qsparse/README.md)
- “Table 1” throughout this note refers to the engine's results table. It covers five models and four baselines.
  The same document has the final speed and memory tables.
  [`doc/JetQSparse_results.md`](https://github.com/jet-ai-projects/TensorRT-Jet-QSParse/blob/81a4035ea6b23622b73cbc45271c7aa524c7c9ef/doc/JetQSparse_results.md)
- The baseline docs are `doc/QUEST.md`, `doc/SparQ.md`, `doc/Loki.md` and `doc/TriAttention.md`.

| | |
|---|---|
| Code | Backend in `tensorrt_llm/_torch/attention/backends/sparse/jqsparse/`. Config class `JetQSparseAttentionConfig` in `tensorrt_llm/llmapi/llm_args.py`. Weight-load hook `Attention.post_load_weights` in `tensorrt_llm/_torch/attention/attention.py` serves `transform_fold`. |
| Final method | NVFP4 cache and dense scan, sparse PV, calibrated key mean, BF16 for block 0 and the current block, dual-mode FP8 prefill and CuTe decode (section 2.1). |
| Defaults | The added options default to off. In that configuration, all 2,346 dumped entries match the earlier internal engine bit for bit (section 6). |
| Models | Qwen3.8-27B, Qwen3.6-35B-A3B, Nemotron 3 Nano and Nemotron 3.5 Lightning ran on one GPU per engine. All five Qwen3.8-2.4T-A95B rows used `Qwen/Qwen3.8-2.4T-A95B-FP8` and the frozen engine on 8-node copies with attention data parallelism (2026-10-06 to 2026-10-20, sections 2.1, 2.4 and 6). “Qwen3.8” alone means Qwen3.8-27B. “The Qwens” means the 27B and 35B models. |

The Table 1 Jet-QSparse rows ran on the frozen engine (2026-10-02). The BF16 reference (2026-10-01) and the four
baselines (2026-10-03) ran on its internal parent, which differs only on code paths for `algorithm: jqsparse`. The
public snapshot at `3113ea4772` edits comments, docstrings and one option description across 19 files in
`tensorrt_llm/` and rewrites the E2M1 to f16 conversion in `cute_dsl_compat.py` with the same PTX at its call sites.
All 504 golden digests for this package's `trt-integrate` kernels match the frozen engine. `tools/make_golden.py`
generates them and `tests/test_golden.py` checks the package against them.

## 1. The method

### 1.1 Role

1. Store every key and value in NVFP4. The packed bytes are 0.289x BF16 at head dimension 256 and 0.297x at 128.
   Higher-precision storage is limited to the two blocks in rule 5.
2. Score every cached key against the NVFP4 query at every decode step (`ranking: exact`). Use those scores to select blocks.
3. Renormalize softmax over the selected 128-token blocks and sum their values. The PV precision can vary.
4. Leave an NVFP4 cache after prefill. Prefill precision can vary. The final recipe runs prefill attention in FP8.
5. Keep at most two 128-token blocks per sequence and attention layer in higher precision, block 0 (the attention
   sink) and the current block. A wider window cuts the memory savings.

The experimental two-level rankings (`ranking: sub2 | sub4 | sub8 | cen16`) scan a shortlist after 32K tokens.
Section 9 covers these and the other experiments outside the recipe.

### 1.2 Storage format

Each token and KV head has a packed K row and a packed V row. Each row holds D/2 bytes of E2M1 codes, D/16 E4M3
scales (one per 16 elements along the head dimension) and one FP32 global scale.

- Compute `s_g = amax / (6 * 448)` per row and `s_b = E4M3(block_amax / 6 / s_g)` per 16 elements. The code is
  `q = RNE_E2M1(x / (s_g * s_b))`. A zero row or block takes scale 1. The low nibble holds the even element.
  Tests compare these bytes bit for bit with the reference's `nvfp4_pack` (1.7).
- A row is 148 B at D = 256 and 76 B at D = 128, against 512 / 256 B in bf16.
- One page is one selection block, so set `tokens_per_block` to 128. Each page holds codes and scales per KV head.
  Triton pools store K block scales in row-major order. CuTe pools use the 128-row chunk order that tcgen05 TMA
  reads. All readers use the pool's layout.
- Pack each query row the same way at every step.

### 1.3 One decode step

With `decode: sparse`, each attention layer follows these steps for every new token.

1. Pack K minus its calibrated mean (1.5) and V into the pool. Write BF16 copies for block 0 or the current block
   in the same launch, using the same centered key. Pure decode also packs Q in that launch.
2. Score the NVFP4 query against every live 128-key block in the NVFP4 pool. Keep each query head's block maximum and
   sum of exponentials in log2 units.
3. Recompute the statistics for block 0 and the current block with their BF16 keys and the same NVFP4 query.
4. Apply the budget (1.4), combine the picks over each GQA group and force the current block. Compact the resulting
   list in block-index order.
5. Run NVFP4 QK and PV over the selected NVFP4 blocks as split-K partials.
6. Run separate partials for the current block and for block 0 if selected. Read their BF16 copies and the NVFP4
   query in f16. Pass these partials to the merge as extra splits.
7. Merge in log2 units, then apply the model's output gate on Qwen3-Next layers.

`decode: dense` skips steps 2-4 and attends to every block. The “dense NVFP4 decode” row in Table 1 measures this path.

### 1.4 Budgets

Kappa is the fraction of live 128-key blocks fetched for one sequence and KV head in one decode step.

| rule | config | blocks kept per (sequence, KV head) |
|---|---|---|
| dense | `decode: dense` | every block (kappa = 1) |
| tau / cap | `budget_file` + `rho` | per query head: the blocks outside its omitted-mass tail `tau`, at most a count cap (the cap wins); union over the GQA group plus the current block |
| fixed | `union_blocks: N` | exactly min(N, live blocks): the top N by the group max of the block mass, current block first, ties to the lower block |
| proportional | `union_frac: f`, `union_min` | min(max(union_min, ceil(f x live)), live), ranked like the fixed budget |

**Tail mass and count cap**

- For query head r, the mass of block b is `P_b = exp2(m_b - M) l_b / sum(...)` over the live blocks.
- Bisection 1 finds the largest theta with `sum(P_b : P_b < theta) <= tau_r`.
- Bisection 2 finds the smallest theta with `count(P_b >= theta) <= cap_b`, where
  `cap_b = clamp(ceil(cap_tok_r * L / 128), 1, nb)`.
- Use `theta_r = max(both)`, so the count cap takes precedence. Each bisection runs `select_iters` steps (16).
- Read `tau_r` and `cap_tok_r` for each attention layer and query head from the budget table (5.1).
- `rho` maps `tau0` by `tau = 1 - (1 - tau0)^s`. Solve for s so `mean(tau) = 1 - rho` across all layers and heads.
  This release uses `tau0 = 0.125` throughout, so each head gets `tau = 1 - rho`. At `rho = 0.40`, the tail target is
  60% omitted mass per head, subject to the count cap. Leave `rho` unset to use `1 - mean(tau0) = 0.875`.

**Bisection precision**

Both thresholds fall on the `2^-select_iters` grid (`2^-16` = 1.5e-5).

- Bisection 2 stops at the grid point above the `(cap_b + 1)`-th mass. It can drop blocks from the top `cap_b` if
  they are in the same grid cell. With three equal blocks and `cap_b = 2`, the head picks none. The GQA union still
  includes the forced current block.
- `theta_r >= 2^-select_iters`, even with a nonbinding cap. The mass omitted by the threshold floor can exceed `tau_r`
  by less than `nb x 2^-select_iters` (below 1/32 at 256K tokens). This matters for `tau` below that bound. Use
  `decode: dense` to attend every block.
- Against the test oracle `reference.select_from_stats`, the kernel picks a superset within one `2^-select_iters`
  cell when `tau` decides. When the cap decides, it picks a subset of the top `cap_b`. Its minimum mass for any pick
  is `2^-select_iters`.
- For fixed and proportional budgets, top-N bisection halves [-1, 2] `select_iters` times. The kernel fills the
  threshold cell in block-index order. The count is exact, with a `3 x 2^-select_iters` tie band for the ranking.
- `jet_qsparse.reference` provides `block_stats`, `select_from_stats` and `decode_blocks` in float64. Pass a row with
  `lens_one >= 1` and slice its statistics to `nb = ceil(L / 128)` live blocks, as in `examples/decode_vs_reference.py`.

**Fixed budgets**

Kappa is `min(N, nb) / nb`. The kernel attends every block through N x 128 tokens. At N = 32, the share falls from
3.1% at 128K to 1.6% at 250K.

**Table 1 operating points**

The four study models ran dense NVFP4 decode, rho = 0.40 and 0.60, and N = 32 / 64 / 128 (4,096 / 8,192 / 16,384 keys).
On real-text benchmarks (section 7), rho = 0.40 fetched these shares of blocks.

- 3-6% on the Qwens and 4-9% on the Nemotrons at 32K-250K contexts
- 17-32% in the 1K -> 16K long generation

Qwen3.8-2.4T-A95B ran dense NVFP4 decode and N = 32 / 64 / 128, which need no budget table.

### 1.5 The two accuracy fixes in the final method

**Key mean** (`transform_file: <model>/mean_sel.pt`, a mean-only transform).

The K store kernel packs `k - mu` using the calibrated mean for each attention layer and KV head (5.2). In exact
arithmetic, `q . (k - mu) = q . k - q . mu`. The shift is constant for every key of a query, so softmax and both
selection rules give the same result before quantization. The store fuses the subtraction into the K pack. Q and
the output need no transform.

`mean_sel.pt` sets `mu = 0` where subtracting the mean made offline attention-output error worse: 16 of 64 heads
on Qwen3.8, 6 of 20 on Qwen3.6, 2 of 12 on Nemotron 3 Nano and 3 of 12 on Nemotron 3.5 Lightning. On the 2.4T, the
file from its serving mesh (5.5) sets `mu = 0` on 40 of 92 heads.

**Block 0 and the current block in bf16** (`bf16_blocks: sink_current`).

Each layer keeps a BF16 side buffer `[slots, 2, 2, KV, 128, D]` for the two blocks while packing every row into the
NVFP4 pool. The dense scan uses the same NVFP4 query to recompute their statistics from BF16. The gather and dense
decode compute a separate partial with the NVFP4 query in f16 and K and V converted from BF16 to f16 (exact within
f16's normal range). FMHA prefill expands these scratch pages from BF16.

A request holds its slot from its first context chunk until the engine frees its cache. Each new current block
overwrites the old ring entry row by row. Set `enable_block_reuse: false` because reused prefixes lack BF16 copies.
Section 9 covers the full-precision and two-term queries, Hadamard rotation, MSE block scales and per-tensor global scales.

### 1.6 Prefill: FP8 attention, dual write (`prefill: fp8`, `prefill_fp8_mode: dual`)

The final recipe uses `dual`, first tested as an ablation of `convert`. At store time, each chunk writes the same
NVFP4 and BF16 bytes as `prefill: fmha`, with the key mean applied (section 6). It also writes raw post-RoPE K and
V to the FP8 arena. Through FlashInfer, trtllm-gen attends to the FP8 prefix and chunk using E4M3 Q, paged E4M3 KV
and BF16 output. The per-layer power-of-two scales (`prefill_fp8_scales`) encode each raw input as `x / s`. The
call folds `s_q * s_k` into the softmax scale and `s_v` into the output scale. Decode reads the NVFP4 pool directly,
just as it does after FMHA prefill.

**Arena capacity**

Each attention layer holds an E4M3 tensor `[P, 2, KV, 128, D]`. With `prefill_fp8_tokens: 0`, capacity is
`max_seq_len + max_num_tokens` plus page slack, enough for one maximal prompt in prefill and one step of chunks.
The manager reserves the arena from the KV-cache byte quota before mapping the V2 pool (3.3). It requires at
least a quarter of the quota to remain.

**Page lifecycle**

The arena assigns pages when the scheduler admits a chunk.

- A request whose first chunk gets no pages runs the FMHA prefill for its whole prefill (*fallback*).
- If a later chunk cannot get enough pages, the request switches to FMHA (*demoted*). In dual mode the NVFP4 pool
  already holds the rows FMHA needs.
- A chunk that leaves exactly one prompt token finishes on the fallback path: the engine may run a 1-token final chunk
  as a decode row.
- Dummy and warm-up requests and requests with a reused prefix never use the arena.
- The arena frees pages when prefill ends or the engine frees the KV cache (finish, cancel or recompute pause).
  Suspension keeps pages. Reverting an allocation undoes the chunk.

**Logs**

At startup, `JQS_FP8_MEMORY` reports the quota before and after the reservation, arena size and bytes per token.
`JQS_FP8_SUMMARY` reports requests, fallbacks by reason, demotions, suspensions, and saturated and NaN elements by
kind and worst layer. It prints at shutdown and every `JQS_FP8_SUMMARY_EVERY` seconds on a context step when counters
have changed.

**Kernel support**

FP8 prefill requires pipeline parallelism off. With block reuse on, the engine warns and sends all requests to
FMHA. In the tested FA4 FP8 kernel, paged lengths gave incorrect results at head dim 256 without an error and
required a source patch at 128. trtllm-gen supports paged KV at both dimensions. It ran within 4% of FA4 at D128 and
faster elsewhere in those tests.

**Other prefill modes**

- `prefill_fp8_mode: convert` (the default when `prefill: fp8`) leaves the K/V rows in the arena during prefill and
  converts them into the NVFP4 pool at the request's last chunk (bf16 -> e4m3 -> NVFP4). It refuses every accuracy
  option, because its conversion uses the plain packer.
- `prefill: fmha` (the engine default) runs trtllm-gen's context FMHA on f16 expansions of the NVFP4 Q/K/V.
- `prefill: native` runs a Triton kernel that follows the reference's native NVFP4 prefill operation for operation.

### 1.7 Against the reference implementation

The reference below is the authors' research implementation and design document, both internal as of 2026-09-25.

| point | reference | here |
|---|---|---|
| KV storage | `nvfp4_pack` | the same bytes |
| pool | per-slot head-major arena, K scales also in CUTLASS chunk order | the V2 paged pool, one 128-token page per selection block, K scales once in the reader's layout; plus, in the final recipe, a 2-block bf16 side buffer per sequence and layer and a transient FP8 arena that exists only during prefill |
| Q | packed per step | packed per step, same packer |
| QK | tcgen05 block-scaled MXF4NVF4 MMA | CuTe kernels: the same MMA. Triton kernels: an f16 tensor-core dot of the dequantised tiles with fp32 accumulation; the E2M1 x E4M3 products are exact either way |
| softmax / PV | per 128-key round, P in f16, `V = f16(e2m1) * f16(e4m3 * gv)`, split-K merge in log2 units | the same operations; the split order differs (fp32 summation order only) |
| selector | two 16-step bisections per query head, union, current block forced; fixed budget `_union_topn` | the same rule. The kernels are rewritten as per-head bit-word kernels with bit-identical block lists. The vector length is `next_pow2(ceil(max_seq_len / 128))`, because a CUDA graph cannot follow the running max length |
| budget | table `[layers][heads]` of `tau0`, `cap_tok`; power map | the same map; the tables are rebuilt by the documented rule (5.1) |
| prefill | whole-sequence attention; native NVFP4 until 2026-09-17, then FA4 fp8 on the bf16 q/k/v | chunked (the engine chunks attention). The final recipe uses FP8 attention on the raw q/k/v through trtllm-gen, close to the reference's FA4 path; `fmha` and `native` remain |
| decode kernel | CuTe-DSL scan / gather at compile-time split geometry | the same kernel ported to the paged pool, with batch, split count and list share as runtime arguments (4.3), or the Triton kernels |
| additions | none | the key mean (1.5), the two bf16 blocks (1.5), the FP8 dual prefill (1.6) |

## 2. Configuration

### 2.1 The final recipe

```yaml
# extra LLM API options (trtllm-serve --extra_llm_api_options <file>, or the LLM(...) keyword arguments)
enable_chunked_prefill: true
kv_cache_config:
  use_kv_cache_manager_v2: true
  tokens_per_block: 128            # the page is the 128-key selection block
  enable_block_reuse: false        # required by bf16_blocks; block reuse also switches the FP8 arena off
  free_gpu_memory_fraction: 0.85
sparse_attention_config:
  algorithm: jqsparse
  decode: sparse                   # 'dense' = every block (the "dense NVFP4 decode" row)
  budget_file: <calib>/jqs_calib/<model>/budget.json   # tau / cap rule; omit for union_blocks
  rho: 0.40                        # or, instead of budget_file + rho: union_blocks: 32 | 64 | 128
  transform_file: <calib>/qtransforms/<model>/mean_sel.pt
  bf16_blocks: sink_current
  prefill: fp8
  prefill_fp8_mode: dual
  prefill_fp8_scales: <calib>/s3_impl/fp8_scales/v2/<model>.json
  decode_kernels: cute             # CuTe at both head dims; 'auto' would serve Triton at head dim 128
```

`<calib>` is the calibration root (5.4). Set `<model>` to `qwen3.8-27b`, `qwen3.6-35b-a3b`, `nemotron3-nano`,
`nemotron3.5-lightning` or `qwen3.8-2.4t-a95b-fp8`. The 2.4T ran fixed budgets, which need no `budget.json` (5.5).
For the four study models, Table 1 used `max_seq_len` 262,144, `max_num_tokens` 8,192, batch 64 and padded CUDA
graphs. See `examples/jet_qsparse/README.md` section 5 for the full settings.

The same recipe with a 64-block budget uses these LLM API arguments.

```python
from tensorrt_llm import LLM
from tensorrt_llm.llmapi import CudaGraphConfig, KvCacheConfig

llm = LLM(
    model="/path/to/Qwen3.8-27B", max_seq_len=262144, max_num_tokens=8192, max_batch_size=64,
    enable_chunked_prefill=True,
    kv_cache_config=KvCacheConfig(use_kv_cache_manager_v2=True, tokens_per_block=128,
                                  enable_block_reuse=False, free_gpu_memory_fraction=0.85),
    sparse_attention_config={
        "algorithm": "jqsparse", "decode": "sparse", "union_blocks": 64,
        "transform_file": "<calib>/qtransforms/qwen3.8-27b/mean_sel.pt", "bf16_blocks": "sink_current",
        "prefill": "fp8", "prefill_fp8_mode": "dual",
        "prefill_fp8_scales": "<calib>/s3_impl/fp8_scales/v2/qwen3.8-27b.json", "decode_kernels": "cute"},
    cuda_graph_config=CudaGraphConfig(enable_padding=True, max_batch_size=64))
```

When a scheduler launches the engine, run the LLM API or `trtllm-serve` through `trtllm-llmapi-launch`, one MPI launch
step per engine.

**Qwen3.8-2.4T-A95B across eight nodes**

Each 8-node copy used 32 GB300 GPUs (4 per node in one NVL72 rack) and the same `sparse_attention_config` with
`decode: dense` or `union_blocks`. The runs used `enable_attention_dp: true`, `--tp_size 32 --ep_size 32`,
`moe_config: {backend: TRTLLM}`, `max_seq_len` 262,144, `max_num_tokens` 2,048, padded CUDA graphs at max batch 24
per rank and KV fraction 0.85. `avg_seq_len: 262144` sets the gated delta net state pool to its 28-slot floor per
rank. Block reuse and KV pool rebalancing were off. Launch each copy as one MPI step with one task per GPU.
`trtllm-llmapi-launch` starts the server on task 0 and workers on the other tasks.

### 2.2 The Table 1 rows

The Jet-QSparse rows use the recipe in 2.1 with the budget fields below.

| Table 1 row | budget fields | fragment (`examples/jet_qsparse/configs/methods/`) |
|---|---|---|
| Jet-QSparse, dense NVFP4 decode | `decode: dense` | `jqs_f_dense.yaml` |
| Jet-QSparse, rho = 0.40 | `decode: sparse`, `budget_file`, `rho: 0.40` | `jqs_f_r40.yaml` |
| Jet-QSparse, rho = 0.60 | `decode: sparse`, `budget_file`, `rho: 0.60` | `jqs_f_r60.yaml` |
| Jet-QSparse, N = 32 / 64 / 128 | `decode: sparse`, `union_blocks: 32 / 64 / 128` | `jqs_f_u32.yaml`, `jqs_f_u64.yaml`, `jqs_f_u128.yaml` |
| Dense bf16 (reference) | no `sparse_attention_config`; the engine's default KV manager and page size | none |

Qwen3.8-2.4T-A95B uses the same fragments for dense BF16, dense NVFP4 decode and N = 32 / 64 / 128. The checkpoint's
FP8 weights are confined to the routed experts. The dense BF16 row uses that checkpoint with a BF16 KV cache and the
model's default V2 manager with 32-token pages.

### 2.3 Every field of `JetQSparseAttentionConfig`

“T1” gives the Table 1 value. The environment can override fields marked *option* when the engine builds its
parameters (section 8.2).

**Method**

| field | default | values | meaning | T1 |
|---|---|---|---|---|
| `algorithm` | `jqsparse` | | selects Jet-QSparse | `jqsparse` |
| `decode` | `sparse` | `sparse`, `dense` | scan -> select -> gather, or attend to every block | `dense` / `sparse` |
| `budget_file` | none | path | JSON `{"tau": [L][H], "cap_tok": [L][H], "meta": ...}`, L attention layers x H query heads; required by `decode: sparse` unless `union_blocks` or `union_frac` is set | rho rows |
| `rho` | none | [0, 1) | retained attention mass, table-wide: s is solved so that `mean(tau) = 1 - rho` over all layers and heads (with the release's uniform tables every head gets `tau = 1 - rho`; a binding cap keeps less); none = the table's own point `1 - mean(tau0)` | 0.40 / 0.60 |
| `union_blocks` | 0 | >= 0 | fixed budget: exactly min(N, live) blocks per (sequence, KV head); tau and cap not read | 32 / 64 / 128 |
| `union_frac` | 0.0 | [0, 1) | proportional budget, exclusive with `union_blocks` | 0.0 |
| `union_min` | 0 | >= 0 | floor of the proportional budget, in blocks | 0 |
| `select_iters` | 16 | >= 1 | bisection steps of the selector | 16 |
| `decode_kernels` | `auto` | `auto`, `triton`, `cute` | decode kernel family (same math); `auto` = CuTe at head dim 256 when available, Triton otherwise | `cute` |

**Prefill**

| field | default | values | meaning | T1 |
|---|---|---|---|---|
| `prefill` | `fmha` | `fmha`, `native`, `fp8` | prefill attention path (1.6) | `fp8` |
| `prefill_fp8_mode` | `convert` | `convert`, `dual` | `dual`: the NVFP4 pool written at store time, the FP8 arena for the prefill attention only | `dual` |
| `prefill_fp8_scales` | none (unit) | path | JSON `{"q": [...], "k": [...], "v": [...]}`, one power of two per attention layer, FP8 value = x / s | v2 file (5.3) |
| `prefill_fp8_tokens` | 0 | >= 0 | arena capacity in tokens, the same in every attention layer; 0 = `max_seq_len + max_num_tokens` plus page slack | 0 |

**Accuracy options**

| field | default | values | meaning | T1 |
|---|---|---|---|---|
| `transform_file` | none | path | *option.* Torch file of an exact per-layer transform `{"attn_layers": [...], "per_layer": {ordinal: {"mu", "s", "hadamard_seed", "rotate_v"}}}`: `k' = H((k - mu) / s)`, `q' = H(q * s)`, optionally `v' = H v` and `o = H^T o'`. Mean-only (no `s`, no Hadamard) = the key mean | `mean_sel.pt` |
| `bf16_blocks` | `none` | `none`, `sink`, `current`, `sink_current`, `sink_window` | *option.* Blocks also kept and read in bf16 | `sink_current` |
| `bf16_window_blocks` | 0 | 1-64 with `sink_window`, else 0 | *option.* R full blocks before the current one (`sink_window` only; out of budget) | 0 |
| `q_precision` | `nvfp4` | `nvfp4`, `full`, `nvfp4x2` | *option.* Query precision of the gather, the dense decode and the prefill; the scan always uses the NVFP4 query | `nvfp4` |
| `scale_search` | `none` | `none`, `mse` | *option.* `mse`: each 16-element block takes the E4M3 scale of {1.0, 0.95, 0.9, 0.85, 0.8} x amax with the least squared error | `none` |
| `global_scale` | `row` | `row`, `tensor` | *option.* `tensor`: one calibrated global scale per (layer, KV head) instead of one per row | `row` |
| `global_scale_file` | none | path | *option.* Calibrated amax for `global_scale: tensor` | none |
| `transform_fold` | false | bool | *option.* Fold the transform's Hadamard (and `s`) into the qkv and o projections at weight load; attention without RoPE, QK-norm or output gate only | false |

**Experimental two-level ranking**

| field | default | values | meaning | T1 |
|---|---|---|---|---|
| `ranking` | `exact` | `exact`, `sub2`, `sub4`, `sub8`, `cen16` | `exact` = the scan of every block; the others rank blocks from every s-th key or from per-block key summaries and scan only a shortlist | `exact` |
| `shortlist_factor` | 4.0 | >= 1 | shortlist = factor x a static budget | |
| `shortlist_blocks` | 0 | >= `union_blocks` | explicit shortlist size for a fixed budget | |
| `shortlist_frac` | 0.25 | (0, 1] | shortlist share of the live blocks under the tau rule | |
| `shortlist_min` | 256 | >= 0 | shortlist floor in blocks | |
| `shortlist_omit` | 0.0 | [0, 1) | > 0: the adaptive shortlist | |
| `tail_mass` | `l1bottom` | `none`, `l1bottom` | how the mass outside the shortlist counts under the tau rule | |

Inherited from the sparse-attention base class: `seq_len_threshold` (not read by Jet-QSparse).

### 2.4 Requirements and refusals

**Requirements**

- The PyTorch backend with the TRTLLM attention backend (the default). Jet-QSparse layers are served by its hooks.
- KV cache manager V2 (`use_kv_cache_manager_v2: true`), `tokens_per_block: 128`, and a KV cache in the model's bf16
  or fp16 dtype (the method packs the cache itself).
- `JQSparseKVCacheManagerV2` supports pure attention. `JQSparseMambaHybridCacheManagerV2` supports Qwen3-Next
  (gated delta net) and Nemotron-H (Mamba). The end-to-end evaluation used the hybrid models below.
- Both families take up to 16 query heads per KV head. Triton needs a power of two in [64, 512] and CuTe needs
  128 or 256 (both tested). The engine's setup checks (`head_dim % 64 == 0`, and `% 128` for CuTe) can pass a
  shape that fails at compile time, such as 192 on Triton.
- `decode_kernels: cute` needs an SM100-family GPU (sm_100 / sm_103), the CuTe DSL (`nvidia-cutlass-dsl`) and head dim
  128 or 256. `auto` falls back to Triton when these are missing.
- Hadamard transforms need a power-of-two head dim.
- For multi-GPU serving, set `enable_attention_dp: true` and use tensor and expert parallelism for the rest of
  the model. Each rank serves its own requests with every query and KV head and loads unsliced calibration files.
  Jet-QSparse runs the single-GPU computation without a collective. We validated attention-DP on Qwen3.6-35B-A3B
  (tp / ep 4, one node) and Qwen3.8-2.4T-A95B (tp / ep 32, 8 nodes). See sections 6 and 10 for validation scope.

**Settings the engine rejects at setup**

- Attention: a mask other than causal, attention sinks, custom mask data, relative attention bias, LoRA on attention,
  and an attention module that fuses RoPE into the backend (the cache needs the post-RoPE key).
- Speculative decoding, i.e. generation rows of more than one token.
- `bf16_blocks` other than `none` together with block reuse, disaggregated serving or a KV-cache connector: a prefix
  restored from elsewhere has no bf16 copy.
- `prefill: fp8` with pipeline parallelism (in `llm_args` and in the manager).
- `prefill_fp8_mode`, `prefill_fp8_scales` or `prefill_fp8_tokens` with a prefill other than `fp8`.
- `prefill_fp8_mode: convert` with any accuracy option.
- `decode: sparse` with no budget: it needs a `budget_file`, `union_blocks` or `union_frac`. `union_blocks` and
  `union_frac` exclude each other.
- A missing `transform_file` or `global_scale_file`. `global_scale: tensor` needs a calibrated amax from a
  `global_scale_file` or from `k_amax` / `v_amax` in a `transform_file`.
- `transform_fold` without a `transform_file`, with quantized projection weights, LoRA or helix context parallelism,
  or on a layer with RoPE, QK-norm or an output gate.
- `shortlist_blocks` without `union_blocks`, or smaller than it (two-level ranking only).

**Tested geometries** (query heads / KV heads / head dim)

- Qwen3.8-27B: 24 / 4 / 256, 16 of 64 layers.
- Qwen3.6-35B-A3B: 16 / 2 / 256, 10 of 40 layers.
- Nemotron 3 Nano and Nemotron 3.5 Lightning: 32 / 2 / 128, 6 of 52 layers.
- Qwen3.8-2.4T-A95B: 64 / 4 / 256 (16 query heads per KV head, the kernels' limit), 23 of 92 layers.

## 3. Engine integration

### 3.1 Files

| file | role |
|---|---|
| `params.py` | `JQSparseParams` (the lowered config, validation, the environment overrides of the accuracy options), `resolve_decode_kernels` |
| `quant.py` | the NVFP4 reference packer and the rho -> tau power map, vendored from the reference |
| `kernels.py` | Triton: K/V store (with the fused key mean and bf16 side store), Q pack, the fused Q pack + store, scan, gather, dense decode, merge, FMHA expansion, native prefill; the pool view `JQSPool`; the decode entry `jqs_decode_attention` |
| `select.py` | block selection: tau / cap rule, fixed and proportional budgets (bit-word kernels, 4.2) |
| `cute_kernel.py`, `cute_decode.py`, `cute_dsl_compat.py` | the CuTe-DSL tcgen05 decode kernels on the paged pool and their launcher (4.3) |
| `bf16_blocks.py` | `bf16_blocks`: side store, scan refinement, bf16 partial, the CuTe block lists without the bf16 blocks, the float64 overlay |
| `prefill_fp8.py` | `prefill: fp8`: arena, FP8 store, trtllm-gen FP8 context attention, conversion, counters and summary |
| `transform.py` | the per-layer q / k / v transforms (key mean, scale, Hadamard) |
| `fold.py` | `transform_fold`: the Hadamard folded into the projections at weight load |
| `cache_manager.py` | V2 managers with the packed pool, the bf16 side buffers, the arena reservation and the refusals |
| `metadata.py` | graph-stable per-step tables: block table, lengths, request index, side-buffer slots, FMHA and FP8 page plans |
| `module.py` | `JQSparseHooks`: every attention call of a Jet-QSparse layer (store, prefill, decode, checks, kappa counters, calibration hooks) |
| `backend.py` | `JQSparseTrtllmAttention`: installs the metadata |
| `reference.py` | float64 definitions the kernels are tested against |
| `calibrate.py` | the budget-table fit (`python -m tensorrt_llm._torch.attention.backends.sparse.jqsparse.calibrate`) |
| `summary.py`, `rank_kernels.py`, `rank_study.py` | two-level ranking (key summaries, level-1 scores) and the ranking-study dumps; experimental |

The integration also touches these shared files, on paths that use `algorithm: jqsparse`.

- `llmapi/llm_args.py`: the config class and the pipeline-parallel guard of the FP8 prefill.
- `sparse/registry.py`, `sparse/hooks.py`: manager, backend and hook dispatch.
- `pyexecutor/_util.py`: the V2 sparse-manager route for hybrid models.
- `fmha/flashinfer_trtllm_gen.py`: exempts the algorithm from the sparse-config demotion to the fallback FMHA op, as for
  the baselines.
- `attention/attention.py`: the `post_load_weights` hook, a no-op unless `transform_fold` is set.

### 3.2 Every attention call

`JQSparseHooks` writes the transformed K/V rows to the packed pool and BF16 side buffer. It sends context rows to
prefill (1.6) and generation rows to decode (1.3), including in mixed batches. It then applies the model's output gate.
The kernels mask keys and zero values past the end of a sequence. A stale value can be NaN, which would reach the
output through `0 * NaN`.

### 3.3 Memory

| item | size | where it is accounted |
|---|---|---|
| NVFP4 K+V | per token: attention layers x KV heads x 2 x (D/2 + D/16 + 4) B; Qwen3.8 18,944 B (bf16: 65,536), Qwen3.6 5,920 (20,480), Nemotrons 1,824 (6,144) | the KV pool |
| bf16 side buffer (`sink_current`) | per layer `[slots, 2, 2, KV, 128, D]` bf16, slots = the V2 index mapper's capacity (129 at max batch 64): Qwen3.8 2,064 MiB, Qwen3.6 645 MiB, Nemotrons 193.5 MiB | a torch allocation made with the manager; the KV-capacity estimation profiles it as non-pool memory, so the pool shrinks by about the fraction times its bytes |
| FP8 arena (`prefill: fp8`) | per layer e4m3 `[P, 2, KV, 128, D]`; at max_seq_len 262,144: 8.50 / 2.66 / 0.80 GiB at max_num_tokens 8,192 (Qwen3.8 / Qwen3.6 / Nemotrons; 4.6% / 1.5% / 0.4% of the KV quota), 16.25 / 5.08 / 1.52 GiB at 262,144 (10.8% / 3.5% / 1.0%) | carved out of the KV-cache byte quota before the pool is mapped |
| FMHA prefill scratch (fallback path) | f16 pages of the attended prefix, 2 x KV x D x 2 B per attended token (1.07 GB for one 256K Qwen3.8 request), plus a 256 MB FMHA workspace | transient |

At pool fraction 0.85 and `max_num_tokens` 262,144, Qwen3.8, Qwen3.6 and the Nemotrons hold 7.33M / 24.94M / 85.78M
tokens in NVFP4 and 2.44M / 7.40M / 25.59M in BF16. The gains are 3.00x / 3.37x / 3.35x with the arena and side
buffer, and would be 3.42x / 3.51x / 3.39x without them. At the served `max_num_tokens` of 8,192, the NVFP4 pools
hold 9.75M / 30.66M / 104.76M tokens.

Qwen3.8-2.4T-A95B, per rank of an attention-DP copy (every rank holds all KV heads of its own requests, so the bytes
per token are the single-GPU ones): 27,232 B per token in NVFP4 against 94,208 B in bf16 (23 attention layers). At the
served options (KV fraction 0.85, max_seq_len 262,144, max_num_tokens 2,048, max batch 24) the FP8 arena takes
11.725 GiB (2,088 pages, 14.8% of the 79.391 GiB KV quota), the bf16 side buffer 1,150.0 MiB (50 index-mapper slots)
and the gated delta net state pool 7.768 GiB (28 slots, the same in every arm). The pool then holds 2,360,832 NVFP4
tokens against 835,584 for dense bf16: 2.825x, and 2.892x the tokens a bf16 cache would hold at the same quota. The
arena and the state pool keep it below the 3.46x byte ratio. The per-rank pool logs and speed jobs report the same
pool sizes.

### 3.4 CUDA graphs and the host

- Decode runs in TRT-LLM's CUDA graphs. Shapes set the grids, lengths come from device memory and
  `ceil(max_seq_len / 128)` bounds the selector's vector length. Steps with context requests run eagerly.
- The first eager call compiles each CuTe mode (about 0.8 s each) and loads the layer's budget and transform files.
  Compiling or loading during capture raises, so the engine warms up eagerly.
- The periodic FP8 summary synchronizes the device (section 10). `JQS_LOG_KAPPA` adds one query pack per layer on CuTe.

## 4. Kernels

### 4.1 Triton family

- The K/V store packs rows into the pool's page layout and handles key centering and BF16 side stores in the same
  launch when configured. The Q pack produces the standard layout. Pure decode fuses Q pack and store by default
  (`JQS_PACK_STORE_FUSED`), writing the same bytes as two launches.
- Scan, gather and dense decode use FP16 tensor-core QK products on dequantized E2M1 x E4M3 tiles, with FP32
  accumulation. The products are exact. P rounds to FP16 and V dequantizes to FP16 for PV. The gather skips the
  BF16 blocks (`EXCL`), whose partials join the merge as extra splits.
- Prefill uses FMHA over FP16 pages expanded from the pool or the native NVFP4 flash-attention kernel.

### 4.2 Selection kernels

- **Tau / cap rule.** `_theta_bits` runs the reference's per-head bisections and writes each head's selection as
  `NB / 32` bit words. `_union_bits` ORs the group's words, forces the current block and compacts the list.
- **Fixed and proportional budgets.** `_theta_bits` writes P rows and `_union_topn_p` takes the top N of the group
  max. This rewrite is gated per GQA geometry and decode batch, because it wins only while the older `_union_topn`
  leaves the GPU idle: it runs up to 16 rows (24 query / 4 KV heads), 56 rows (16 / 2) and 64 rows (32 / 2), and up to
  16 rows on other geometries.
- **Identity.** Every variant gives bit-identical block lists. `JQS_SELECT_BITS=0` and `JQS_TOPN_GATE=0` restore the
  earlier kernels, or the ungated rewrite, for A/B checks.
- **Qwen3.8-2.4T-A95B** (64 query / 4 KV heads) uses the default bound of 16 rows. The gated, ungated and earlier
  kernels gave identical block lists and counts at batch 1-80 (section 6).

### 4.3 The CuTe decode kernels (`decode_kernels: cute`)

`cute_kernel.NVFP4PagedDecodeSplitK` ports the reference's dense decode, scan and gather to the paged pool.

- Per CTA: one (split, row, KV head), 10 warps (8 compute, 1 tcgen05 MMA, 1 TMA load).
- Loads: K, its E4M3 scales (chunk order) and the V codes and scales come in by TMA per 128-key block, into a
  multi-stage pipeline.
- QK is the block-scaled MXF4NVF4 MMA with keys on M (`S^T [128 keys x n_q]` in TMEM).
- Softmax runs in registers with P in f16. V is dequantised to f16 in shared memory (`V = f16(e2m1) * f16(e4m3 * gv)`),
  and PV is computed as `O^T = V^T P^T`.
- Split-K partials are merged in log2 units (`_jqs_merge_cute_kernel`). The scan publishes per-block `(m, l)` for the
  shared selector.

CuTe and Triton use the same bytes, exact FP4 products, FP32 scale order, P/V rounding and merge. Their FP32 sums
run in different orders.

**Paged pool changes**

- The kernel addresses page regions through the block table's request index.
- Batch, split count and the minimum list share per split are runtime arguments, so one compile per mode serves
  every CUDA-graph batch size.
- CTAs with no block return at once. The merge reads the splits that own blocks.
- The kernel zeros the V scales for dead rows.

**Optimization steps**

We timed each step with ablation knobs during the port. From v3 on, we also checked dense and gather outputs for
bit identity. These nodes lacked performance counters.

| step | Qwen3.8 dense, 128K x 32 | Nemotron dense, 128K x 32 |
|---|---:|---:|
| Triton (reference point) | 2.77 ms | 0.70 ms |
| v1: the reference kernel on the paged pool | 1.88 ms | 0.91 ms |
| v2: the fp32 row scales TMA'd with the block's pipeline stage; runtime geometry, empty CTAs return | 1.40 ms | 0.65 ms |
| v3: the softmax thread that owns a key writes its P row straight into the PV B operand | 1.25 ms | 0.50 ms |
| v4: phased V dequantisation (every code / scale load of the round first) | 1.18 ms | 0.49 ms |
| v5 (D = 256): each 8-lane group reads a rotating quarter of its key's code row (32 banks per load) | **1.04 ms** | 0.49 ms |
| every compute stage ablated (the TMA + pipeline floor, 6.7 TB/s) | 0.74 ms | 0.29 ms |

v6 (scan only): a scan split owns whole rounds of 4-5 blocks, which makes the scan 1.04-1.15x faster at 8K-32K.

The release adds the two-term query path (`q_precision: nvfp4x2`) to the existing single-query kernel. Separate
launches fuse the Q pack and store and build the block list that excludes the BF16 blocks (`cute_decode.py`,
`bf16_blocks.py`).

**Launch rule**

Across 6 cells x 3 geometries, the worst case took within 1.12x the time of the best setting.

- `n0` is the power of two <= 16 x SMs / (rows x KV heads), the Triton rule.
- Dense decode and scan use `n0 / 2` splits. The gather uses `n0 / 4`.
- the scan and the gather take at least 4 list slots per split.
- Host side: pointer tuples and stream handles are cached (about 20 us per eager kernel call), and scratch comes from
  the persistent arena.

### 4.4 Which family serves

- **The engine's `decode_kernels: auto`** (its default) serves CuTe at head dim 256 when the GPU and the CuTe DSL allow
  it, and Triton otherwise.
- **At head dim 128 CuTe is the faster family end to end**, measured with the dense scan on the Nemotrons:
  - +1-6% on the sparse arms at 32K / 128K / 250K contexts
  - +4-14% on the dense NVFP4 decode
  - -3% .. +4% in the short-context long generation
- **The engine's `auto` still keeps Triton at head dim 128**, so that its defaults reproduce the engine before the final
  method's options (an internal commit, not published). The final recipe sets `decode_kernels: cute` at both head
  dims.
- **This package's `auto`** (`new_pool(..., kernels="auto")`, the default, and `resolve_kernels("auto", head_dim)`) is
  the final recipe's choice: CuTe at head dim 128 and 256 where the GPU and the CuTe DSL allow it, Triton otherwise.
  The engine uses `params.resolve_decode_kernels`, which ships with the kernel modules. The package API picks its
  family through `resolve_kernels`.
- **Both families** support GQA groups of up to 16 query heads per KV head. Head dims: Triton takes a power of two in
  [64, 512], CuTe 128 or 256 (tested: 128 and 256).

## 5. Calibration artifacts

The recipe uses a budget table, key mean and FP8 scales per model. Fixed budgets use only the key mean and scales.
The baseline docs cover their two additional files. See `examples/jet_qsparse/README.md` section 4 for regeneration
commands and 5.5 below for the 2.4T's calibration.

### 5.1 Budget table (`budget_file`, the rho rows)

The reference's page 16 describes its internal `tau_{qwen,nemotron}_p99.json` tables as p99 per-head token demand
from a cap-lifted run. `calibrate.py` recreates the procedure with a uniform `tau0`, since the reference reports
the mean and leaves the per-head shaping unspecified.

- `tau0` = 0.125 for every (layer, head), the published tables' mean.
- `cap_tok` = per (layer, head), the p99 over decode steps of the fraction of the context, in 16-key pages, that the
  head needs to keep its omitted mass <= `tau0`. It is measured with the sparse operator at `tau0`, the cap lifted
  (`cap_tok = 1`), eager, at the evaluation's prefill geometry (8,192-token chunks).
- Calibration prompts came from held-out data.
  - Five RULER tasks at dataset seed 7 and lengths 32K and 128K, with thinking off.
  - 8 LiveCodeBench problems dated 2023-05..2024-07, before the evaluation window, thinking on, up to 16,384 new tokens.
- We stopped the run when each layer and head had at least 4.6 times the reference sample count, recorded in each
  table's `meta`. A new run applies the same rule to new traffic. For exact reproduction use the Table 1 files (5.4).

### 5.2 Key mean (`transform_file`)

- **Source data.** We dumped raw Q/K/V with dense NVFP4 decode in eager mode and 8,192-token chunks (about 21 GB
  across the four models).
  - Two AIME25 problems (doc ids 9 and 12), using the evaluation's sampling settings and up to 24,576 new tokens.
  - One 32K and one 128K window from the RULER Gutenberg corpus.
- **`mean.pt`.** Per (attention layer, KV head), `mu` = the equal-weight mean of the source requests' key means. The 32K
  window is dropped as a prefix copy of the 128K one.
- **`mean_sel.pt`.** `mean.pt` with `mu = 0` on the KV heads where the offline screen found the subtraction harmful:
  the per-request attention-output error got worse with it (counts in 1.5).
- Section 4 of `examples/jet_qsparse/README.md` documents the procedure. The dump hook (`qkv_dump.py`) is separate
  from the engine package, and the key-mean tools are separate from this repository.

### 5.3 FP8 prefill scales (`prefill_fp8_scales`, v2)

- **Audit.** A smoke run with `prefill: fp8` (convert mode, unit scales), `JQS_FP8_AUDIT=1` and 8K chunks prints, per
  attention layer, the amax / s of the Q / K / V rows. The prompts: 6 RULER 32K, 2 RULER 128K, 2 GPQA, 1 AIME25.
- **v1.** Per layer, the power-of-two `s` that puts amax / s in (112, 224].
- **v2**, used for Table 1, keeps K at unit scale. Scaling K gave no gain and clipped one Nemotron layer's keys on
  256K prompts. Q and V use 2x their v1 scale for one binade more headroom.
- With v2, 256K RULER prompts saturate no value on any of the four models.

### 5.4 Files and checksums

The reproduction scripts take `JQS_CALIB_ROOT`, written as `__CALIB__` in method fragments. The paths below are
relative to that root. The internal Table 1 set contains 20 files (29.9 MB), including two baseline calibrations.
The table lists the model files' MD5s. See `examples/jet_qsparse/configs/calib_artifacts.md5` for the full list.

| model | `jqs_calib/<model>/budget.json` | `qtransforms/<model>/mean_sel.pt` | `s3_impl/fp8_scales/v2/<model>.json` |
|---|---|---|---|
| `qwen3.8-27b` | `e641e2939adde97e45773f6db5cf3409` | `0588f25e0326f7b6dac8dc3cce0335ee` | `1672b4f05cdf8f19047468315dca7dc9` |
| `qwen3.6-35b-a3b` | `2fac46031719e10a58532b37aaf0445b` | `2f0293338ebc2feda7166f65c78bc2f2` | `654652f7e5d2f9112e09f86cd74cfdaa` |
| `nemotron3-nano` | `ac1e3a26e69e20e44b2651cb17eed67e` | `a2d5998ce130dda4113dc7b6657e873c` | `ec9669baf82bab853d44b0ec6eb41db7` |
| `nemotron3.5-lightning` | `d4e9f48b93ed957c5ba05719cd8d173e` | `b65ed5e47093869e398c615ea702fca6` | `64c5a6b11594d29170924d5e4269bfb2` |

### 5.5 Qwen3.8-2.4T-A95B: calibration at the serving mesh

The 2.4T's fixed-budget runs need only the key mean and FP8 scales. We used the procedures in 5.2 and 5.3 with
per-rank outputs on its 8-node serving mesh (tp / ep 32, attention-DP, `max_num_tokens` 2,048).

- **Key mean.** Q/K/V dumps under the dense NVFP4 decode: AIME25 doc ids 9 and 12 (up to 24,576 new tokens) and a 32K
  and a 128K Gutenberg window, 20 GB. `mean.pt` comes from the two AIME25 requests and the 128K window (the 32K window
  is dropped as a prefix copy), the screen ran on one node, and `mean_sel.pt` keeps the mean on 52 of the 92 KV heads.
- **FP8 scales.** We audited unit scales on 6 x 32K and 2 x 128K Gutenberg windows, 2 GPQA prompts and 1 AIME25 prompt.
  For each layer we took the largest amax across ranks and applied v2 (K at unit scale, Q and V at twice the audited scale).
- **256K check.** We ran dense NVFP4 decode with both files on 5 prompts of 261,120 tokens. All 32 ranks recorded
  zero saturated values, NaNs, fallbacks and errors. The largest amax / s at exit was 152.0 for V, against E4M3's 448.
- The prompts include 2 of the 30 AIME25 problems, and the audit includes 3 benchmark items. The files store
  activation statistics (sections 5.2 and 5.3).
- The dumps, the audit and the 256K check ran on a copy of the frozen engine that adds a rank-aware Q/K/V dump hook, a
  per-rank audit flush, a per-rank pool log and a finite-row check, all inert when unset (a development copy, which
  served no evaluation row). These hooks are not part of this tree (10), nor are the dump and check jobs. The v2 rule
  over every rank's audit lines is `examples/jet_qsparse/calibration/fp8_scales.py`, given one audit log per rank.

| file (under `<calib>`) | md5 |
|---|---|
| `qtransforms/qwen3.8-2.4t-a95b-fp8/mean_sel.pt` | `f77c8bd824965c4bfcae3c446a77e61d` |
| `s3_impl/fp8_scales/v2/qwen3.8-2.4t-a95b-fp8.json` | `141739486cf37adf0247809f0beaece3` |

Neither file is in the 20-file set of 5.4 or in `examples/jet_qsparse/configs/calib_artifacts.md5`.

## 6. Verification

We tested the base path with every option off on 2026-09-25 to 2026-09-28. All 230 tests in the engine's
`tests/unittest/_torch/attention/sparse/jqsparse/` suite passed again on the final engine (2026-10-02).

- Packer, rho map and selector are bit-identical to the vendored reference functions.
- Kernels are checked against float64 attention on three geometries.
- CuTe is checked against Triton on the same data, and CUDA-graph replay against eager.
- In live `JQS_CHECK` runs on the four models, every stored key matched the reference pack. Selections differed
  within the near-tie band (mean Jaccard >= 0.999). Outputs stayed within 5.3e-3 of max|out| of exact attention over
  the kernel's selection.

**Final engine checks**

| check | result |
|---|---|
| every new option off vs the engine before them (an internal commit, not published) | bit-identical, 2,346 / 2,346 dumped entries |
| key mean + bf16 blocks + the other options added for the final method vs the engine they were developed on | bit-identical, about 1.1M dumped entries (kernel, store, module, CUDA graph and selection dumps) |
| FP8 dual vs `prefill: fmha` | byte-identical NVFP4 pool, bf16 side buffer and key summaries at every step; decode rows bitwise equal: 78 / 78 cases (13 option sets x 3 geometries x 2 kernel families) |
| feature suites | bf16 blocks 401 / 401; the dual-mode merge 86 / 86; review regressions 153 / 153; FP8 prefill 85 + 61; arena canaries and counters 21; arena lifecycle fuzz 144 (seeds 0-47); the suites of those added options 206 + 294 + 1,314 (one by-design expected failure) |
| end-to-end smokes, four models | 56 runs (CUDA graphs and eager `JQS_CHECK`), rc 0, no traceback |
| FP8 arena during the smokes | 48 summaries with fallback 0, demoted 0, errors 0, saturated 0, NaN 0 |
| FP8 prefill checks during the smokes | 2,736 checks with `dual_pool_exact` and `dual_side_exact` true |
| live decode checks | stored key == reference pack and bf16 current-block key exact in every check; dense decode within 3.8e-3 of the float64 reference's scale; final rho = 0.40 arm (eager runs on real prompts) within 4.0e-3 of exact attention over the kernel's own selection |
| FP8 prefill vs float64 on the raw e4m3 operands | relative L2 <= 9.7e-3 (Qwen3.8), 8.8e-3 (Qwen3.6), 3.5e-2 (Nano), 2.5e-2 (Lightning) |
| adversarial reviews | two each of the accuracy fixes, the FP8 prefill and the merged final engine; findings fixed before each freeze |

The feature suites live outside the engine repo's `tests/unittest/`.

**Multi-GPU serving with attention-DP**

Before serving Qwen3.8-2.4T-A95B, we registered pass rules and tested attention-DP at each level below, ending with
A2 on the model's serving mesh.

| level | what ran | result |
|---|---|---|
| L0, host | the cache sizing and the transform loader's head mapping: 59 cases, 30 of them on a CPU-only host and all 59 in the container with the engine's own `Mapping` | all pass: attention-DP gives the single-GPU bytes per token at every tp of 1-64 (bf16 / NVFP4 / FP8: Qwen3.6-35B-A3B 20,480 / 5,920 / 10,240 B, Qwen3.8-2.4T-A95B 94,208 / 27,232 / 47,104 B); under attention tensor parallelism (tp 2 / 4 / 8 / 16) the loader picks the heads that the weight split gives each rank |
| L1, one GPU | the kernels at the 2.4T geometry, 64 / 4 / 256 | this repository's unit suite 230 / 230 and 77 / 77 gating cases: CuTe and Triton fixed-budget block lists identical in every (row, KV head) at N = 32 / 64 / 128 (192 lists, lengths up to 250,000 and a forced tie); scan statistics bitwise identical for 4-256 rows x KV heads; the three top-N kernels identical at batch 1-80; FP8 prefill within 0.0159 relative L2 of float64, its dual-mode pool and side buffer byte-identical to `prefill: fmha`'s; FMHA prefill within 3.65e-3 |
| L2a: Qwen3.6-35B-A3B at tp / ep 4 with attention-DP, one node | bring-up of dense bf16 and the four arms run on the 2.4T (dense NVFP4 decode, N = 32 / 64 / 128) | 5 / 5 arms healthy on all 4 ranks, 0 tracebacks, serve options equal to the single-GPU runs' |
| L2b: the same | stress, with CUDA graphs and eagerly with `JQS_CHECK`: one request (three ranks run only padding dummies), one 250K prompt with 63 short ones, a small pool (pauses), cancellations | 40 / 40 jobs pass: 1,560 sparse-decode checks within 5.26e-3 of exact attention over the kernel's own selection (bound 1e-2), stored keys and bf16 current-block keys equal to the reference, every dummy row finite, every arena released; the selection's Jaccard with the float64 reference ranking reported, not gated (min 0.9394) |
| L2c: the same | 256 prefix probes per arm, 248-250 of them eligible (2 greedy tokens, top-20 log-probs), attention-DP against single-GPU, with a second single-GPU run as the noise floor | 4 / 4 Jet-QSparse arms pass: top-1 agreement 0.980-0.992 (bounds 0.956-0.964), log-prob differences within their bounds, no probe with KL > 1, the method effect (Jet-QSparse - bf16) equal on both meshes within 2 SE |
| L2d: the same, reported, not a gate | paired accuracy of the five arms on GPQA-Diamond / AIME25 / LCB v6, three seeds (42, 43, 44), attention-DP against the single-GPU runs | no difference detected in 27 contrasts (one BH); equivalence of the method effect across meshes shown on GPQA-Diamond and AIME25, not on LCB v6 (below) |
| A2: Qwen3.8-2.4T-A95B at tp / ep 32 with attention-DP, 8 nodes | N = 64 and the dense NVFP4 decode at unit FP8 scales without the key mean: eager `JQS_CHECK` with a prompt on each of the 32 ranks, then CUDA graphs | per arm 5,888 decode, 13,248 FP8-prefill and 2,208 FMHA checks within tolerance (N = 64's own-selection error <= 4.94e-3, dense decode <= 3.83e-3, FP8 relative L2 <= 1.203e-2, FMHA <= 3.82e-3; selection Jaccard reported, min 0.8824); a 262,016-token prompt prefilled and decoded under CUDA graphs; the V2 pool matching its replay on every rank (2,360,832 NVFP4 tokens per rank, from the per-rank pool logs of the engine copy of 5.5) |

- The first full L1 run exposed a test harness defect. We fixed the harness and reran L1 under the same rules.
- L2b's first run has no valid verdict: its registered scoring compared the sparse decode with dense attention over
  every key (ruled a defect of the check), and a later scoring that required a Jaccard of exactly 1 failed on that
  requirement alone. The standard of the table was registered before a fresh re-run of all of L2b, whose eager half ran
  on the engine copy of 5.5 for its dummy-row check.
- In L2d, we pooled the four arms and compared the Jet-QSparse vs BF16 effect under attention-DP and on one GPU. The
  difference was -2.39 points on LCB v6 (90% CI -4.35 to -0.43, equivalence margin 4.2, nominal p = 0.048). After BH
  correction the 12 per-arm differences of differences were inconclusive. The interaction between attention-DP and
  Jet-QSparse on Qwen3.6-35B-A3B remains open.
- All 52 accuracy runs on the 2.4T used one engine manifest with the registered serving options and calibration MD5s
  (coverage audit passed). The comparisons use dense BF16 on the same 8-node mesh. Every Jet-QSparse speed job
  reported zero fallbacks, errors, saturation and NaNs in its FP8 summary.

**Deployment checks**

- `JQS_CHECK=1` prints float64 comparisons for the first decode rows of each layer and for prefill rows:
  `JQS_CHECK_PREFILL` lines, and `JQS_CHECK_PREFILL_FP8` with `dual_pool_exact` / `dual_side_exact`. Run it without
  CUDA graphs. With them, only eager steps are checked, and the engine's 262,143-token warm-up request uses up the
  `JQS_CHECK_STEPS` decode checks of every layer before a real prompt arrives.
- The log lines `Jet-QSparse: decode served by ...` and `... decode rows of mixed prefill+decode batches are served by
  Jet-QSparse` confirm the served path. A process that shuts down cleanly (`LLM.shutdown()`, interpreter exit) ends
  with a `JQS_FP8_SUMMARY` line. A server that is killed prints only the periodic ones: the evaluation fleet is torn
  down that way, and a short run can print none.
- Each rank prints its own `JQS_FP8_MEMORY`, served-by and `JQS_FP8_SUMMARY` lines. With `JQS_CHECK`, give each rank
  a request and check its log, since it checks only the rows it serves.

## 7. Results

The full engine results are in `doc/JetQSparse_results.md`.

**Four study models, one GPU per engine**

- **Decode TPOT vs dense bf16** (real-text prompts, two replicate jobs per arm):
  - Qwen3.8 reaches 1.27-1.98x at 32K-250K contexts and 1.03-1.14x in the 1K -> 16K long generation.
  - Qwen3.6 reaches 1.12-1.59x and 0.99-1.07x, respectively.
  - The Nemotrons reach 0.95-1.14x across the workloads. They use full attention in 6 of their 52 layers.
- For one 250K prompt, FP8 prefill speeds up time to first token by 1.35x on Qwen3.8, 1.46x on Qwen3.6 and 1.25x
  on the Nemotrons.
- At the same memory in the benchmark configuration, the KV pools hold 3.00x / 3.37x / 3.35x the BF16 tokens
  (3.3). The paper's serving allocation measures 2.58x / 2.76x on the Qwens. Where 48 or 64 requests overflow the
  BF16 pool (128K prompts and 8K outputs), rho = 0.40 delivers 1.98-2.16x the BF16 output rate.
- Table 1 reports accuracy as mean ± SD over seeds 42-44. Section 1 of `doc/JetQSparse_results.md` has the paired
  item-level test results.

**Qwen3.8-2.4T-A95B, eight nodes per engine**

Each speed job built one attention-DP serving copy in process at the settings in 2.1. Every rank received the same
load of real-text prompts. We ran two replicate jobs per arm, plus a third for N = 32 and N = 64 under a registered
rule. See `doc/JetQSparse_results.md` section 7 for the tables.

- **Decode TPOT vs dense BF16.** Speedups are 1.05-1.08x at 32K x 23 requests per rank, 1.16-1.30x at 128K x 6
  and 1.09-1.18x at 250K x 3. Dense NVFP4 gives 1.06x / 1.16x / 1.09x. The N = 32 and N = 64 replicates overlap at
  128K x 6. The dense BF16 step gets shorter as the batch shrinks with nearly the same KV per rank (69.2 / 59.7 / 47.2 ms).
  That points to work outside the KV cache, including experts and collectives. These timings measure the full step.
- **Time to first token** of one prompt: 1.03x at 32K, 1.10-1.11x at 128K and 1.17-1.19x at 250K-262K faster than dense
  bf16 (59.5-59.8 s against 70.7 s at 262,016 tokens), at the served 2,048-token chunks. It is a prefill effect: the
  four arms share the FP8 prefill, and no FMHA-prefill twin was run on this model.
- **KV pool:** 2.825x the dense bf16 tokens per rank (3.3). A batch that needs twice the dense bf16 pool (12 x (128K +
  8K) per rank) runs at 1.42-1.49x the dense bf16 output rate, prefill included, with every request admitted at once.
- **Accuracy.** Table 1 reports mean ± SD over seeds 42-43, so an SD over 2 runs has 1 degree of freedom. Dense BF16
  pools 4 runs on the grids (two replicates per seed) and 2 on Terminal-Bench. Paired tests detected no loss at
  p < 0.05 on GPQA-Diamond, AIME25, LCB v6 or Terminal-Bench 2.1. We applied Benjamini-Hochberg correction across all
  16 contrasts. In benchmark order, MDD80 is 2.62 / 0.80 / 2.00 / 6.77 points (dense NVFP4 decode), 2.47 / 0.78 / 2.36 / 8.38
  (N = 32), 2.11 / 0.95 / 2.25 / 8.99 (N = 64) and 2.45 / 0.44 / 2.25 / 7.74 (N = 128). AIME25 is near its ceiling
  at 99.3 in dense BF16, with 4-5 of the 30 problems informative. Terminal-Bench means are 1.1-3.9 points below dense
  BF16 (78.7-81.5 against 82.6), with MDD80 of 6.8-9.0 points. Section 1 of `doc/JetQSparse_results.md` has the protocol.

## 8. Diagnostics and environment variables

### 8.1 Optional settings

| variable | default | effect |
|---|---|---|
| `JQS_CHECK` | off | `1`: eager float64 checks (section 6) |
| `JQS_CHECK_STEPS` | 4 | checked decode steps per layer |
| `JQS_CHECK_EVERY` | 0 | `n > 0`: check every n-th step instead |
| `JQS_CHECK_MIN_LEN` | 256 | shortest kv length checked |
| `JQS_LOG_KAPPA` | 0 | `n > 0`: device counters of fetched / live blocks inside the decode graphs; prints `[jqsparse] KAPPA = ...` every n-th context step of the first attention layer and at exit. On the CuTe path it adds a standard-layout query pack per layer and step. The Table 1 runs used 20 |
| `JQS_FP8_SUMMARY_EVERY` | 120 | seconds between `JQS_FP8_SUMMARY` prints, which synchronise the device; `0` = at shutdown only. Set 0 when timing |
| `JQS_FP8_AUDIT` | off | `1` with `prefill: fp8`: per-layer amax / s, saturated and subnormal shares, and the power-of-two scale that would put the amax in (112, 224], printed at exit (input of 5.3) |
| `JQS_POOL_HASH` | off | `1` (eager): a digest of each request's packed prompt rows per layer at its first decode step |
| `JQS_MEM_PROBE` | off | `1`: per context step, the allocator peak over the attention layers and the largest transient of one attention block |
| `JQS_CALIB_DIR` | unset | budget calibration: record per-head token demand samples (eager) |
| `JQS_CALIB_TAUS` | `0.0625,0.125,0.25,0.5` | the taus recorded |
| `JQS_CALIB_MIN_LEN` | 1024 | shortest context recorded |
| `JQS_GS_CALIB_OUT` | unset | write a `global_scale_file` (tensor global scale calibration; TP1, eager) |
| `JQS_GS_MARGIN` | 1.0 | factor on a calibrated amax |
| `JQS_DUMP_DIR` | unset | ranking-study dumps (eager), with `JQS_DUMP_WINDOW` (24), `JQS_DUMP_PERIOD` (256), `JQS_DUMP_WINDOWS` (6), `JQS_DUMP_MIN_LEN` (4096), `JQS_DUMP_MAX_ROWS` (6) |
| `JQS_FUSED_PACK` | 1 | `0`: a two-level CuTe step packs Q twice (same bytes) |
| `JQS_PACK_STORE_FUSED` | 1 | `0`: store and Q pack as two launches on pure decode steps (same bytes) |
| `JQS_SELECT_BITS` | 1 | `0`: the earlier selection kernels (same block lists) |
| `JQS_TOPN_GATE` | 1 | `0`: the fixed-budget rewrite at every batch size (same block lists) |
| `JQS_SCAN_TABLE` | 0 | `1`: measured scan split tables instead of the split rule (experiments; slower on mixed-length batches) |

### 8.2 Overrides of the accuracy options

`JQS_Q_PRECISION`, `JQS_TRANSFORM_FILE`, `JQS_SCALE_SEARCH`, `JQS_GLOBAL_SCALE`, `JQS_GLOBAL_SCALE_FILE`,
`JQS_BF16_BLOCKS`, `JQS_BF16_WINDOW_BLOCKS` and `JQS_TRANSFORM_FOLD` override their settings when the engine builds
parameters. Logs show the effective values. Empty variables leave their settings alone. `none` or `off` clears a
file option. Leave all eight unset to use the configuration as written.

## 9. Outside the method

The engine includes these experiments and ablations separately from the Table 1 recipe.

- **Two-level ranking** (`ranking: sub<s> | cen16` with the `shortlist_*` and `tail_mass` fields): breaks rule 2 of 1.1.
- **`q_precision: full | nvfp4x2`:** no detected accuracy effect, neither for the full query in the fix ablation nor
  for the two-term query (with the folded Hadamard) on the Nemotrons. On the CuTe kernels the full-precision gather
  falls back to Triton.
- **Hadamard rotation** (a `transform_file` with `hadamard_seed`, `rotate_v`) and **`transform_fold`:** dropped. On
  Qwen3.8 they made RULER variable-tracking answers echo the prefix into the answer cap. On the Nemotrons, folded, they
  showed no detected effect.
- **`scale_search: mse` and `global_scale: tensor`:** no gain in the offline screen.
- **`bf16_blocks: sink` or `current` alone** (ablations of `sink_current`), and **`sink_window`** (outside the 2-page
  budget).
- **`prefill: fmha | native`** and **`prefill_fp8_mode: convert`:** earlier prefill paths. `fmha` remains the FP8
  prefill's fallback.
- **`union_frac` / `union_min`:** not evaluated in Table 1.

Earlier experiments evaluated outside the release

- FP8 storage for the two BF16 side blocks
- A Qwen3.8-only FP8 prefill change for RULER variable tracking at 256K
- A fused rank -> top-N -> scan -> pick launch that matched outputs bit for bit and took longer to run

## 10. Known issues and limits

- **RULER variable tracking at 256K on Qwen3.8.** FP8 prefill costs 10-14 points. Answers echo the prefix up to
  RULER's 30-token cap. We use RULER as a separate diagnostic from the benchmarks that determine the accuracy verdict.
- **Batch TTFT on the Qwens.**
  - With four 250K prompts in one batch, launching a 250K Jet-QSparse prefill step holds the executor's host thread for
    seconds under the overlap scheduler. The median TTFT from submission is 0.86x of dense
    bf16's on Qwen3.8 and 0.73x on Qwen3.6, against 0.74x and 0.68x at batch 1.
  - With the overlap scheduler off, the Qwen3.8 batch ratio is 0.774x. The cause of the host stall is still open.
- **The FP8 summary syncs the device.** The periodic `JQS_FP8_SUMMARY` (every 120 s by default) calls
  `torch.cuda.synchronize` on the scheduler path. Set `JQS_FP8_SUMMARY_EVERY=0` for timing.
- **The arena is a fixed reservation.** The engine reserves `max_seq_len + max_num_tokens` FP8 tokens from the KV quota
  at every traffic level. On Qwen3.8 with `max_num_tokens` at 262,144, that takes up to 10.8% of the quota.
- **Fixed budgets at long contexts.** The kernel attends every block through N x 128 tokens. At 250K, N = 32 keeps
  1.6% of the blocks. On Qwen3.6 and the Nemotrons, fixed-budget RULER losses appear at 128K-256K.
- **Nemotron long generation.** For 1K -> 16K, sparse decode runs at 0.96-0.98x dense BF16 speed on Lightning. The Nano
  timing has about +/- 5% uncertainty.
- **`decode_kernels: auto` at head dim 128** keeps the slower Triton family (4.4). Set `cute` explicitly.
- **Qwen3.8-2.4T-A95B evaluation scope.** The thinking-only model ran the four benchmarks in section 7 over two seeds
  (42-43), one FP8 checkpoint and one 8-node serving configuration. Dense BF16 is the reference for dense NVFP4 and the
  fixed budgets. Terminal-Bench 2.1 is the agentic benchmark, with MDD80 of 6.8-9.0 points. SWE-bench Verified is planned.
- **The FP8 arena on Qwen3.8-2.4T-A95B** takes 11.725 GiB per rank, 14.8% of the KV quota at `max_num_tokens` of 2,048.
  The arena and state pool bring token capacity to 2.825x dense BF16, compared with the 3.46x packed-byte ratio (3.3).
- **Multi-GPU validation used attention-DP** (section 6). Attention tensor parallelism splits query heads across ranks,
  and the budget loader requires all query heads for the layer. With more ranks than KV heads, each rank holds part
  of a KV head's query group. Fixed budgets then rank blocks using the heads on that rank.
- **Calibration files can collide across ranks.** `JQS_FP8_AUDIT` prints at interpreter exit, so a launcher that
  terminates workers early can lose the audit. Each rank writes its `JQS_CALIB_DIR` samples to the same `layer_<L>.pt`
  and overwrites prior ranks' samples. `JQS_GS_CALIB_OUT` requires an attention tensor-parallel size of 1. Under
  attention-DP, each rank writes to the same file. Qwen3.8-2.4T-A95B used separate rank-aware calibration hooks (5.5).

## 11. History and evidence

The 2026-09-25 to 2026-09-28 version covered Triton and CuTe v5, FMHA and native prefill, the earlier rho 0.875 and
0.40 settings, and two-level ranking results. `doc/JetQSparse_results.md` gives the final results, paired item-level
tests and protocol disclosures for all five models. The detailed ablation records, per-contrast statistics and run
logs are internal.
