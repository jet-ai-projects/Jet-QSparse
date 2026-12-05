# Jet-QSparse: Accelerating Agentic LLM Inference with 4-Bit Sparse Attention

<div align="center">
<a href="https://arxiv.org/abs/2611.01022"><img src="https://img.shields.io/static/v1?label=arXiv&message=Jet-QSparse&color=red&logo=arxiv" alt="arXiv"></a> &ensp;
<a href="https://huggingface.co/papers/2611.01022"><img src="https://img.shields.io/static/v1?label=Hugging%20Face&message=Paper&color=yellow&logo=huggingface" alt="Hugging Face Paper"></a> &ensp;
<a href="https://jet-ai-projects.github.io/Jet-QSparse/"><img src="https://img.shields.io/static/v1?label=Project&message=Page&color=00A86B" alt="Project Page"></a> &ensp;
<a href="https://github.com/jet-ai-projects/TensorRT-Jet-QSParse"><img src="https://img.shields.io/static/v1?label=Serving&message=Code&color=76B900&logo=github" alt="Serving Code"></a> &ensp;
<a href="./LICENSE"><img src="https://img.shields.io/static/v1?label=License&message=Apache-2.0&color=blue" alt="License: Apache-2.0"></a>
</div>

## 💡 Introduction

https://github.com/user-attachments/assets/ffc101a9-3b41-4cfb-80bd-cca09e4ab1ad

`jet-qsparse` provides Blackwell kernels for long-context decoding with block-sparse attention and an NVFP4 KV cache.
For serving and reproducing the paper's speed and KV-pool measurements, use the
[TensorRT-LLM integration](https://github.com/jet-ai-projects/TensorRT-Jet-QSParse).

### News

- [2026.12] `trt-integrate` tracks upstream TensorRT-LLM in the [integration repository](https://github.com/jet-ai-projects/TensorRT-Jet-QSParse). `main` contains the paper's pinned engine, baselines and reproduction kit.
- [2026.12] Released the kernel package and the [TensorRT-LLM integration](https://github.com/jet-ai-projects/TensorRT-Jet-QSParse).
- [2026.11] Jet-QSparse [paper on arXiv](https://arxiv.org/abs/2611.01022).

### Contents

- [Jet-QSparse: Accelerating Agentic LLM Inference with 4-Bit Sparse Attention](#jet-qsparse-accelerating-agentic-llm-inference-with-4-bit-sparse-attention)
  - [💡 Introduction](#-introduction)
    - [News](#news)
    - [Contents](#contents)
  - [Installation](#installation)
  - [Quick Start](#quick-start)
    - [Check against the float64 reference](#check-against-the-float64-reference)
    - [Time a decode step](#time-a-decode-step)
    - [Call the kernels from an engine](#call-the-kernels-from-an-engine)
  - [How It Works](#how-it-works)
  - [API](#api)
  - [Results](#results)
  - [Tests](#tests)
  - [Hardware Requirements](#hardware-requirements)
  - [Project Structure](#project-structure)
  - [Contributing](#contributing)
  - [Acknowledgements](#acknowledgements)
  - [Contact](#contact)
  - [License](#license)
  - [BibTeX](#bibtex)

## Installation

Use Python 3.10 or later on a Blackwell GPU. Install the extras for the features you need.

```bash
git clone https://github.com/jet-ai-projects/Jet-QSparse.git
cd Jet-QSparse
pip install .                    # Triton kernels (Blackwell GPUs; validated on GB300)
pip install ".[cute]"            # + the CuTe DSL decode kernels (SM100 family: B200, GB200, B300, GB300)
pip install ".[fp8-prefill]"     # + the FP8 / FMHA prefill through FlashInfer
pip install ".[test]"            # + pytest
```

The Triton and CuTe kernels compile on first use. FMHA and FP8 prefill also download FlashInfer kernels and compile
a module with `nvcc` on that run. If you install `nvcc` with `pip install "cuda-toolkit[nvcc]"`, set `CUDA_HOME` to
its `nvidia/cu13` directory.

| Stack | Versions |
|---|---|
| Golden recording | GB300 (sm_103), TensorRT-LLM 1.3.0rc27 container, Python 3.12, torch 2.14, Triton 3.8, nvidia-cutlass-dsl 4.8.0.dev0, flashinfer-python 0.6.18 |
| All golden cases match bit for bit | TensorRT-LLM 1.4.0rc4 container, torch 2.14, Triton 3.8, nvidia-cutlass-dsl 4.8.0, flashinfer-python 0.7.3 |
| Public PyPI wheels | torch 2.15.0, Triton 3.9.0, nvidia-cutlass-dsl 4.8.1, cuda-python 13.5.0, flashinfer-python 0.7.5.post1, numpy 2.5.5. Tests pass with golden comparisons skipped for the different compiler stack. |

## Quick Start

### Check against the float64 reference

```bash
python examples/decode_vs_reference.py                    # auto: CuTe where it runs, else Triton
python examples/decode_vs_reference.py --kernels triton --blocks 16
```

The example checks the packing of four sequences (1 to 9,000 tokens). It decodes one token per sequence with
`Budget.dense()` and `Budget.fixed`, then compares the outputs with `jet_qsparse.reference` in float64. For the fixed
budget it also checks block statistics and verifies that each KV head keeps `min(N, live blocks)` in ascending order,
includes the current block and agrees with the reference selection within the tie band. A failed check, nonfinite
output or maximum relative error of `2e-2` or more returns a nonzero exit status.

### Time a decode step

```bash
python benchmarks/bench_decode.py --cells 128kx16 32kx32 --budgets dense n64
```

The benchmark times one layer's fused store and decode on synthetic data, with key centering and BF16 copies of the
first and current blocks. It reports median CUDA graph replay time for Triton and for CuTe when available.

### Call the kernels from an engine

Start with the [API example](#api). The [integration guide](docs/integration.md) covers block tables, request slots,
CUDA graphs and FP8 prefill.

## How It Works

At each decode step, a full-attention layer runs four operations.

1. Pack the new token's K and V into the NVFP4 pool. When key centering is enabled, subtract the calibrated per-head
   mean from K first. Each row stores `D/2` bytes of E2M1 codes, `D/16` E4M3 scales and one FP32 scale. The row takes
   148 bytes at head dimension 256, compared with 512 in BF16. The optional BF16 side buffer holds block 0 and the
   current block.
2. Score the NVFP4 query against the live keys. For each 128-token block and query head, the scan keeps a maximum
   and a sum of exponentials.
3. Keep one block list per KV head, including the current block. Fixed (`union_blocks`) and fractional (`union_frac`)
   budgets rank blocks by their maximum attention mass across the query heads in the group. The calibrated budget
   uses `rho` to adjust the table's omitted-mass target `tau`. It keeps up to `ceil(cap_tok * live_tokens / 128)`
   blocks per query head, then unions the picks.
4. Recompute QK and sum values over the selected blocks as split-K partials. If the BF16 side buffer is attached,
   read the selected BF16 copies. Merge the partials in log2 units.

Prefill packs context rows into the same pool. Context attention can use FP8 copies of the raw K and V through
FlashInfer's trtllm-gen kernel, FP16 expansions from the NVFP4 pool, or native NVFP4 through Triton.

## API

An engine allocates pages and tracks request state. It calls `jet_qsparse` per attention layer and step with the same
kernel arguments as the TensorRT-LLM integration. The example uses `.[fp8-prefill]` for `prefill_fmha`.

```python
import jet_qsparse as jqs

pool = jqs.new_pool(num_slots, kv, d)                   # one layer's NVFP4 pages (or memory=<your uint8 tensor>)
side = jqs.attach_side_buffer(pool, max_requests)       # optional: block 0 + current block in bf16
mean = jqs.load_key_mean("mean_sel.pt", attn_layers, layer, head_dim=d, num_kv_heads=kv)   # optional
budget = jqs.Budget.fixed(64)                           # Budget.dense() / Budget.fraction(f, min_blocks) /
                                                        # jqs.load_budget("budget.json", rho, layer_ordinal,
                                                        #                 attn_layers=attn_layers)
# before any CUDA-graph capture: the captured decode's own table, side slots and bound
jqs.warmup(pool, max_batch, h, budget=budget, block_table=block_table, side_slots=slots, max_live_blocks=maxb)

# every step: store this step's K / V (post-RoPE), then attend
jqs.store_kv(pool, k, v, block_table, req_idx, positions, key_mean=mean, side=(slots, kv_lens))
jqs.prefill_fmha(q_ctx, pool, block_table, ctx_req, ctx_lens, ctx_cached, sm_scale=d ** -0.5, output=o_ctx,
                 side_slots=slots)
jqs.decode(q_gen, pool, block_table, req_gen, kv_lens_gen, budget=budget, sm_scale=d ** -0.5, output=o_gen,
           side_slots=slots, key_mean=mean, max_live_blocks=maxb)
```

Calls validate shapes, dtypes, strides, devices and host lists before launch. The engine must supply valid slot IDs,
rows, positions and lengths because checking device table values would synchronize the GPU. See the
[integration guide](docs/integration.md) for the full contract.

- Each decode row must satisfy `1 <= kv_lens <= 128 * block_table.shape[1]` and `ceil(kv_lens / 128) <= max_live_blocks`.
  A bound that's too small can silently drop live blocks. `max_live_blocks=None` uses the table width. Pad captured
  batches with live dummy rows (`kv_lens` of 1 on a reserved slot). A call with no rows is a no-op.
- For BF16 queries with a separate store, call `warmup` with the captured decode's pool, budget, side slots and block
  table. For other query dtypes or `fused_store=`, run the exact step eagerly once before capture.
- Use one CUDA stream or order the streams that share decode scratch, the FMHA workspace and FP8 arena pages. CuTe
  serves one CUDA device per process.
- `Budget.table` and `load_budget` apply a cap of `cap_b` blocks per query head. Near-ties can leave fewer blocks than
  the cap, and the bisection excludes blocks below `2^-select_iters` of a head's mass, even at `tau = 0`. Use
  `Budget.dense()` to include every block. See [the selection rules](docs/method.md) in section 1.4.

| Group | Functions |
|---|---|
| Pool | `new_pool`, `attach_side_buffer`, `page_bytes`, `slot_bytes`, `resolve_kernels` |
| Budgets | `Budget.dense()`, `Budget.fixed(n)`, `Budget.fraction(f, min_blocks)`, `Budget.table(tau, cap_tok)`, `load_budget` |
| Store and decode | `store_kv`, `decode` (also with the store fused into the query pack: `fused_store=`), `warmup` |
| Prefill | `prefill_fmha` (FlashInfer trtllm-gen on f16 expansions), `prefill_native` (Triton), `FP8Prefill` (the FP8 dual prefill) |
| Calibration files | `load_key_mean`, `key_mean`, `load_fp8_scales`, `load_budget`; `python -m jet_qsparse.calibrate` fits a budget table from captured samples |
| Experimental | `jet_qsparse.experimental` (two-level rankings, other transforms and packers), `jet_qsparse.debug` (diagnostic switches) |

See the [cache and calibration formats](docs/format.md), [integration guide](docs/integration.md) and
[method and benchmarks](docs/method.md).

## Results

We measured time per output token with the paper's TensorRT-LLM engine on one GB300 per configuration. Each timing
run uses batch 16, 128K context, real-text prompts, 1,024 output tokens and 64 blocks per KV head. Accuracy comes from
separate runs on GPQA-Diamond, AIME25, LiveCodeBench v6, Terminal-Bench 2.1 and SWE-bench Verified. We used paired
tests against dense BF16 and applied the Benjamini-Hochberg correction. The paper reports the other budgets and baselines.

| Model | Attention layers x KV heads x head dim | Decode speedup over dense BF16 | Packed KV bytes per token vs BF16 | KV-pool tokens vs BF16 (bench) | Accuracy at N = 64 |
|---|---|---:|---:|---:|---|
| Qwen3.8-27B | 16 x 4 x 256 | **1.94x** | 0.289x | 3.00x | no detected loss |
| Qwen3.6-35B-A3B | 10 x 2 x 256 | **1.57x** | 0.289x | 3.37x | no detected loss |
| Nemotron 3 Nano | 6 x 2 x 128 | **1.11x** | 0.297x | 3.35x | nominal only (AIME25 -1.98 points, q = 0.16) |
| Nemotron 3.5 Lightning | 6 x 2 x 128 | **1.13x** | 0.297x | 3.35x | no detected loss |

The Nemotrons run full attention in 6 of 52 layers. The pool column uses the benchmark allocation (pool fraction 0.85,
`max_num_tokens` 262,144). With the paper's serving allocation, Qwen3.8-27B holds 2.58x and Qwen3.6-35B-A3B holds 2.76x
as many KV tokens as dense BF16. See [the memory accounting](docs/method.md) in section 3.3.

The reproduction kit provides stand-in calibration for fixed-budget and dense NVFP4 speed runs. Exact accuracy
reproduction requires the unpublished original calibration files.

## Tests

```bash
pip install ".[cute,fp8-prefill,test]"     # the full suite: every optional part
pytest tests                               # TensorRT-LLM imports are blocked in every test (tests/conftest.py)
JQS_TEST_SHUFFLE=7 pytest tests            # in a random (seeded) order (modules, then the tests of each module)
python tools/sync_from_trtllm.py "/path/to/TensorRT-Jet-QSParse" --check
```

Replace `/path/to/TensorRT-Jet-QSParse` with the `trt-integrate` checkout. This branch supplies the kernels, their
tests and the upstream pull request. The paper's `main` snapshot has the same kernel code with different comments,
docstrings and tests. See [Contributing](CONTRIBUTING.md) for the sync procedure.

For the full suite, install every extra and use an SM100-family Blackwell GPU. Tests skip components their GPU or
extras cannot run. API validation, calibration loaders, compatibility and FP8 prefill scheduling also have CPU tests
(`tests/test_api_validation.py`, `tests/test_loaders.py`, `tests/test_api_fp8_schedule.py`, `tests/test_compat.py`).

`tools/make_golden.py` records SHA-256 digests from the TensorRT-LLM backend. The cases cover stores, all decode
budgets, prefills and CUDA-graph replays on Triton and CuTe, across four geometries, lengths 1 to 256K and batches 1
to 64. `tests/test_golden.py` checks the outputs bit for bit when GPU architecture and the torch, Triton, CuTe DSL and
FlashInfer versions match the recording. The float64 reference tests cover other stacks.

Recordings live in a local `tests/golden/golden.json` or the path in `JQS_GOLDEN=<file>`. Every recorded case must run
and every case in `tests/golden_cases.py` must be recorded. For kernel changes, set `JQS_REQUIRE_GOLDEN=1` so a missing
GPU, missing recording or stack mismatch fails the check. Use `JQS_GOLDEN_PARTIAL=1` for a recording limited by
`make_golden.py --families / --geoms`.

## Hardware Requirements

| Component | GPU | Software |
|---|---|---|
| Triton kernels (store, scan, select, gather, native prefill) | Blackwell, for E2M1 conversion with `cvt.rn.f16x2.e2m1x2` | torch >= 2.14.0a0, Triton >= 3.8 |
| CuTe DSL decode kernels | SM100 family (B200, GB200, B300, GB300) | `nvidia-cutlass-dsl` >= 4.8.0.dev0, `cuda-python` |
| FP8 / FMHA prefill | SM100 family | `flashinfer-python` >= 0.6.18, `nvcc` for its JIT module |
| Kernel limits | Head dimension 64 to 512 in powers of two for Triton, 128 or 256 for CuTe. Up to 16 query heads per KV head, with 128-token pages. | |
| Validated | GB300 (sm_103) only | the stacks under [Installation](#installation) |

## Project Structure

```
Jet-QSparse/
├── src/jet_qsparse/
│   ├── api.py               # the documented API: pools, budgets, store / decode, prefills, calibration loaders
│   ├── kernels.py           # Triton kernels on the paged NVFP4 pool
│   ├── select.py            # block selection: per-block (max, sum-exp) statistics -> block lists
│   ├── cute_decode.py       # CuTe DSL tcgen05 decode: host side
│   ├── cute_kernel.py       # CuTe DSL split-K decode kernel (sm_100a / sm_103a)
│   ├── cute_dsl_compat.py   # E2M1 -> f16 conversion for the CuTe kernels, on every supported DSL version
│   ├── prefill_fp8.py       # FP8 prefill over a transient FP8 KV arena
│   ├── bf16_blocks.py       # block 0 and the current block, also kept in bf16
│   ├── quant.py             # NVFP4 packing; the budget table's rho -> tau map
│   ├── transform.py         # per-layer q / k / v transforms: the key mean, and experimental ones
│   ├── reference.py         # plain-PyTorch definition: the kernels' test oracle
│   ├── calibrate.py         # fits a budget table (tau, cap_tok) from captured samples
│   ├── params.py            # parameter types
│   ├── experimental.py      # kernel options outside the method
│   ├── rank_kernels.py      # (experimental) two-level block ranking
│   ├── summary.py           # (experimental) per-block key summaries
│   ├── debug.py             # diagnostic switches
│   └── _compat.py           # stand-ins for the engine symbols the kernel modules import
├── tests/                   # kernel tests, golden bit-identity, reference paths, API
├── tools/                   # sync_from_trtllm.py, make_golden.py
├── benchmarks/              # bench_decode.py
├── examples/                # decode_vs_reference.py
└── docs/                    # format.md, integration.md, method.md
```

## Contributing

Send kernel changes to the TensorRT-LLM integration first. See [Contributing](CONTRIBUTING.md) for checks and
pull requests.

## Acknowledgements

The kernels use [Triton](https://github.com/triton-lang/triton) and the CuTe DSL from NVIDIA
[CUTLASS](https://github.com/NVIDIA/cutlass). FP8 prefill uses [FlashInfer](https://github.com/flashinfer-ai/flashinfer),
and the paper's engine uses [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM).

## Contact

Use [GitHub Issues](https://github.com/jet-ai-projects/Jet-QSparse/issues) for questions and bug reports.

## License

The code uses the [Apache License 2.0](./LICENSE). See [NOTICE](./NOTICE) for provenance and dependency licenses.

## BibTeX

```bibtex
@misc{jetqsparse2026,
  title = {{Jet-QSparse}: Accelerating Agentic {LLM} Inference with 4-Bit Sparse Attention},
  author = {Haozhan Tang and Hao Kang and Meng Lu and Yecheng Wu and Zerui Wang and Seokho Han and
            Haocheng Xi and Shuo Yang and Song Han and Han Cai},
  year = {2026},
  eprint = {2611.01022},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG},
  url = {https://arxiv.org/abs/2611.01022}
}
```
