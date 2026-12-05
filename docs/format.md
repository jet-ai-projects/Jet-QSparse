# Storage and file formats

`store_kv` writes the packed pool for decode and prefill. `jet_qsparse.reference` reads the same bytes in float64.

## NVFP4 rows

A key or value row holds `D` elements for one token and KV head. Triton supports power-of-two head dimensions from 64
to 512. CuTe supports 128 and 256, the dimensions we tested in both families.

| part | bytes | content |
|---|---|---|
| codes | `D / 2` | Two E2M1 values per byte. The low nibble holds the even element. Each nibble is `sign << 3 \| i`, where `i` indexes (0, 0.5, 1, 1.5, 2, 3, 4, 6). |
| block scales | `D / 16` | one E4M3 scale per 16 consecutive elements |
| global scale | 4 | FP32 |

`jet_qsparse.params.jqs_row_bytes` gives `row_bytes = D/2 + D/16 + 4`. At `D` = 256, an NVFP4 row uses 148 B and a BF16
row uses 512 B. At `D` = 128, they use 76 B and 256 B. The Triton packer matches `jet_qsparse.quant.nvfp4_pack_reference`
bit for bit.

```
s_g = amax(row) / (6 * 448)                       (1.0 for an all-zero row)
s_b = E4M3(amax(block of 16) / 6 / s_g)           (1.0 for an all-zero block)
q   = round_half_even_to_E2M1(clamp(x / (s_g * s_b), -6, 6))
value read back = e2m1(q) * s_b * s_g
```

## Pages and slots

A page holds one selection block of 128 consecutive tokens for one sequence, layer and role (K or V). The KV heads sit
back to back. Head `h` starts at byte `h * 128 * row_bytes` and has three arrays.

```
codes          [128, D/2]    uint8
block scales   [128, D/16]   E4M3
global scales  [128]         fp32
```

`jet_qsparse.page_bytes` gives `page_bytes = KV * 128 * row_bytes`.

A slot holds a block's K page followed by its V page. `jet_qsparse.slot_bytes` gives `slot_bytes = 2 * page_bytes`.
The layer pool is a contiguous uint8 tensor `[num_slots, slot_bytes]`. The block table maps a request's block `i`
(tokens `[128 i, 128 i + 128)`) to a slot index.

CuTe reads K block scales in tcgen05 BlockScaledBasicChunk order. Scale `j` of row `r` sits at byte
`(j // 4) * 512 + (r % 32) * 16 + (r // 32) * 4 + j % 4` in the scale region. Triton pools store those same scales
in row-major order, as do V pages in both families. `new_pool(..., kernels="cute" | "triton")` picks the layout that
`store_kv` writes.

## The bf16 side buffer (block 0 and the current block)

`attach_side_buffer(pool, R)` adds a BF16 tensor `[R, 2, 2, KV, 128, D]`. Its axes are request slot, block entry
(0 for block 0, 1 for the current block), role (0 for K, 1 for V), KV head, row and element. After a store step, rows
in either block have BF16 copies for scan statistics, gather, dense decode and prefill. The NVFP4 pool holds every row.

## The transient FP8 prefill arena

`FP8Prefill` uses an E4M3 tensor `[P, 2, KV, 128, D]` per layer (page, K or V, KV head, row, element). It stores raw
K and V divided by their power-of-two scales for prefill attention. Each context chunk gets pages, and each request
gives those pages back when prefill ends.

## Calibration files

Each file belongs to one model. Its attention-layer ordinal is the layer's position in the ordered list of KV-bearing layers.

**Budget table** (`budget.json`, `load_budget`). The JSON format is
`{"tau": [[...] per query head] per attention layer, "cap_tok": [[...]] , "meta": {...}}`, with rows in ascending
attention-layer order. Each head has a finite omitted-mass budget `tau` in `[0, 1)` and a finite cap `cap_tok` in
`(0, 1]` on the fraction of the live context it can select. `load_budget` and `Budget.table` enforce these ranges.

The retained-mass setting `rho` maps the table by `tau = 1 - (1 - tau0) ** s`. The exponent `s` makes
`mean(tau) = 1 - rho` across the table. With the release's uniform tables, every head gets `1 - rho`. The loader reads
`tau0` in float32 and uses the engine's mapping, so entries below about 3e-8 act as 0. With `rho = None`, the loader uses
the table's own point, subject to float32 rounding of `1 - tau0`. `load_budget` rejects an all-zero `tau0`. Use
`Budget.table(zeros, cap_tok)` for a cap-only budget.

`calibrate.fit` (`python -m jet_qsparse.calibrate --samples-dir <dir> --out budget.json`) reads one model's calibration
samples from the engine. Use one `layer_<idx>.pt` per attention layer, with the index matching the payload's `layer`.
The table follows file-index order, and `meta.layers` records that order. `load_budget(..., attn_layers=)` checks the
row count and matches `meta.layers` against the model when that field is present. Missing, extra or duplicate files can
shift the row mapping.

**Key mean** (`mean_sel.pt`, `load_key_mean`). Save a dictionary with `torch.save`.

```python
{"attn_layers": [layer indices], "per_layer": {ordinal: {"mu": float32 [KV, D], "s": None,
                                                         "hadamard_seed": None, "rotate_v": False}}}
```

The store packs `k - mu`. In exact arithmetic, subtracting `q . mu` from every score leaves softmax unchanged.
`load_key_mean` requires `mu`, accepts `s` and `hadamard_seed` as `None` or absent, and expects `rotate_v` to be `False`.
Entries with other transforms, including `k_amax` or `v_amax`, belong to `jet_qsparse.experimental`.

**FP8 prefill scales** (`load_fp8_scales`). JSON `{"q": [...], "k": [...], "v": [...]}` holds one power-of-two scale
per layer for each role (FP8 value = x / s). With no file, all scales are 1.
