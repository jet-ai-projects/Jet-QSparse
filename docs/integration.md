# Integrating the kernels into an engine

The engine manages the paged pool, request slots and per-step tables. At each attention layer and step, it stores
keys and values, runs prefill on the context rows, then decodes the generation rows. TensorRT-LLM implements this
sequence in its KV-cache manager, attention metadata and attention hooks. `jet_qsparse.api` wraps the same calls.

## Pool

Create one pool per attention layer with `new_pool`, or wrap engine memory with `new_pool(..., memory=t)`. The pool
is a `[num_slots, slot_bytes]` uint8 tensor. Each slot holds a 128-token block's K page followed by its V page
(`docs/format.md`). Allocate slots as a request grows, as with a 128-token bf16 paged cache, using the NVFP4 page size.

The pool's layout is specific to one kernel family (`kernels="cute"` or `"triton"`), chosen at creation. For `memory=`,
pass a contiguous uint8 CUDA tensor with a 16-byte aligned base address so CuTe can build TMA descriptors.
`slot_bytes` is a multiple of 256, which keeps each slot aligned. Triton accepts power-of-two head dimensions from
64 to 512. CuTe accepts 128 and 256, the two head dimensions we test.

The engine can also allocate two kinds of per-layer state.

- A bf16 side buffer (`attach_side_buffer(pool, R)`) with `R` request slots
- An FP8 prefill arena (`FP8Prefill`), whose pages count toward KV-cache memory

## Per-step tables (device tensors)

| Name | Dtype and shape | Contents |
|---|---|---|
| `block_table` | int32 `[rows, max_blocks]`, unit column stride | Unscaled slot ID for each block of each request |
| `req_idx` | int32 `[tokens]` | Batch row for each packed token row |
| `positions` | int64 or int32 `[tokens]` | Position of each token in its request |
| `kv_lens` | int32 `[tokens]` | Request length for each token row after this step, including the current decode token |
| `side_slots` | int32 `[rows]` (at least `block_table.shape[0]`) | Side-buffer slot for each batch row, when enabled |

The 1-D tables are contiguous. `k` and `v` have shape `[tokens, KV, D]`. `q` and `output` both have shape
`[tokens, H, D]`. Use the pool's `KV` and `D`, with unit stride over `D`. Row and head strides can vary, so views
of a fused QKV projection work.

Pack context rows first, one request at a time. For `prefill_native` and `prefill_fmha`, `q` holds exactly
`sum(ctx_lens)` rows. Each context request has an int32 batch row (`ctx_req`). The prefill builds the first token row
of each chunk, its length and its previously cached token count from the host lists.

The API checks shapes, dtypes, strides, devices and host lists before launching a kernel. The engine guarantees the
following bounds on device values. Reading those values back would synchronize the device during CUDA graph capture.
Out-of-range values can cause out-of-bounds GPU reads or writes.

- `0 <= block_table[r, b] < num_slots` for every block read or written.
- `0 <= req_idx < block_table.shape[0]`.
- `0 <= positions < 128 * block_table.shape[1]`.
- `1 <= kv_lens <= 128 * block_table.shape[1]`. Every decode row is live (see "CUDA graphs" for padding).
- `0 <= side_slots < R`, the side buffer's request slots.

- Call `store_kv` before attention reads the pool. It writes the step's K and V rows and fills the side buffer for
  block 0 and the current block when enabled. In a decode-only step, use
  `decode(..., fused_store=dict(k=, v=, positions=))` to store one token per row during query packing.
- Pass one token per generation row. Speculative multi-token rows are unsupported.
- Give each request a side-buffer slot from its first context chunk until you free its KV cache. A suspended
  request keeps its slot. Use the side buffer with prefixes built in place, since block reuse and KV transfer
  leave it without block 0.
- Use logical positions and lengths within each request. Position `p` is in `block_table[row, p // 128]`.
- Pass the same `key_mean` to `store_kv` and `decode`. The mean-only transform centers keys and leaves queries as is.
- `store_kv`, `decode`, `prefill_native`, `prefill_fmha` and `FP8Prefill` launch nothing on empty steps. `warmup`
  needs at least one row.

## CUDA graphs

Decode grids depend on tensor shapes. Lengths, tables and slots come from device memory at replay. Keep prefill
eager, including the context store, attention and FP8 arena.

- Set `max_live_blocks = ceil(max_seq_len / 128)` as a static bound. Each row's block count `ceil(kv_lens / 128)`
  must fit both that bound and `block_table.shape[1]`. The selector covers only
  `max(16, next_pow2(max_live_blocks))` blocks. Beyond that range it silently drops later blocks, including the
  current block, which only the bf16 side buffer still covers. Pass `None` to use the block-table width as the bound.
- Pad a captured batch with live dummy rows. Set `kv_lens` to 1 and give each dummy a reserved slot in column 0
  of `block_table` and a reserved side slot if used. A table budget can read block 0 even for a zero-length row.
- Keep the per-step tables, budget tensors, key mean and side buffer at stable addresses. Build one `Budget.table`
  per layer and reuse it.
- Compile the CuTe kernels and allocate decode scratch before capture. A first CuTe call during capture raises.
  CuTe specializes on dense or sparse budget, presence of side slots, H, KV, D, block-table width and row stride,
  and pool size (`num_slots`). For bf16 queries without fused store, call
  `warmup(pool, rows, heads, budget=..., block_table=..., side_slots=..., max_live_blocks=...)` with the captured
  decode's settings once per pool geometry and captured batch size. `warmup` uses only the block table's width
  and row stride. For `fused_store=` or another query dtype, run the exact step once eagerly just before capture.
  This also works for plain bf16 decode and is what the TensorRT-LLM graph runner does.

## Streams and devices

Calls share per-device decode scratch and FMHA workspace, and each `FP8Prefill` shares its page allocator. Captured
graphs reuse the scratch addresses. Use one CUDA stream or order streams with events (`s2.wait_stream(s1)`).
Serialize graph replays with other replays and eager decodes. The selection tensors from
`decode(..., return_selection=True)` are scratch views valid until the next decode.

Use one CUDA device per process and make it current with `torch.cuda.set_device` before the first call. Each API
call sets the pool's device for the duration of the call. Triton pools can use other GPUs in the same process,
each with its own scratch. CuTe compiles for the first device and raises on a second. The first GPU's SM count
sets the PV gather's split counts for the process. The gather runs after block selection, and its split count
affects speed and the low bits of the output through the merge order.

## The FP8 prefill (`FP8Prefill`)

Register a request with `fp8.add_request(request_id, prompt_len)` when it arrives. Call `fp8.release(request_id)`
when you free its KV cache.

1. Set `plan = fp8.begin_step([(request_id, chunk_len), ...])` with the context chunks in row order. Each request
   appears at most once, with `1 <= chunk_len <=` its remaining prompt. `begin_step` validates the whole schedule
   before admitting any chunk. It returns `None` when every chunk will run through `prefill_fmha`.
2. At each layer, run `store_kv(...)`, then `fp8.store(layer, plan, k, v, req_idx, positions)` and
   `fp8.attention(layer, plan, q, sm_scale=..., output=..., pool=..., block_table=...)`. Inside `fp8.attention`,
   requests without arena pages use `prefill_fmha` over the NVFP4 pool. Decode always reads that pool.
3. Call `fp8.end_step(plan)` after the step, or `fp8.cancel_step()` if it never ran. `begin_step` raises while a
   step is open. `store`, `attention` and `end_step` use the open step's plan. Canceling rolls back admission
   with the arena's `revert_chunk`.

Pack context rows first, in chunk order. For those rows, `req_idx` is the chunk index and `positions` is the
cached length plus the offset in the chunk. Pass the full step tensors if convenient.
`fp8.store` reads only the context rows, and `fp8.attention` touches only their `q` and `output` rows. Order
`block_table` and `side_slots` by chunk as well.

Run steps on one CUDA stream or order the streams explicitly. Pages freed by `end_step` or `release` go to the
next `begin_step` without device synchronization.

## Sizes

Each token uses `2 * KV * row_bytes` NVFP4 bytes per layer, compared with `2 * KV * D * 2` for bf16. Per layer,
add `R * 2 * 2 * KV * 128 * D * 2` bytes for `R` side-buffer slots and `P * 2 * KV * 128 * D` for `P` FP8 pages
when enabled.

## Configuration fields

The TensorRT-LLM integration uses `sparse_attention_config` (`JetQSparseAttentionConfig`, `docs/method.md` 2.3).
The standalone API exposes the same choices through calls and arguments.

| engine field | API |
|---|---|
| `decode: dense` | `Budget.dense()` |
| `union_blocks: N` | `Budget.fixed(N)` |
| `union_frac: f`, `union_min: m` | `Budget.fraction(f, m)` |
| `budget_file` + `rho` | `load_budget(path, rho, layer_ordinal, attn_layers=...)`, a `Budget.table` |
| `select_iters` | `Budget.table(tau, cap_tok, select_iters=...)`; the other budgets and `load_budget` use the default, 16 |
| `transform_file` with a key-mean file (`mean_sel.pt`) | Pass `load_key_mean(...)` as `key_mean=` to `store_kv` and `decode`. Other transforms are in `jet_qsparse.experimental`. |
| `bf16_blocks: sink_current` | `attach_side_buffer(pool, R)`, then `side=(slots, kv_lens)` in `store_kv` and `side_slots=` in `decode`, `warmup` and the prefills |
| `prefill: fmha` / `native` | `prefill_fmha` / `prefill_native` |
| `prefill: fp8` with `prefill_fp8_mode: dual` | `FP8Prefill` (dual mode only) |
| `prefill_fp8_scales` | `load_fp8_scales(path, attn_layers)`, passed as `scales` to `FP8Prefill` |
| `decode_kernels` | `new_pool(..., kernels=...)`. When CuTe is available, the API's `auto` uses it at head dimensions 128 and 256. The engine's `auto` uses it at 256 only (`docs/method.md` 4.4). |
