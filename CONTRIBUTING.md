# Contributing to Jet-QSparse

## How this repository relates to TensorRT-LLM

Make kernel and `tests/test_jqs_*.py` changes on the `trt-integrate` branch of
[jet-ai-projects/TensorRT-Jet-QSParse](https://github.com/jet-ai-projects/TensorRT-Jet-QSParse)
first, then sync them here. That branch follows current TensorRT-LLM and supplies the upstream pull request.
The fork's `main` is the paper's pinned snapshot. The sync script copies the backend from
`tensorrt_llm/_torch/attention/backends/sparse/jqsparse/` into `src/jet_qsparse/` with the standalone shims.
Substitute the path to your `trt-integrate` checkout below.

```bash
python tools/sync_from_trtllm.py "/path/to/TensorRT-Jet-QSParse" --write   # copy the kernel modules and tests
python tools/sync_from_trtllm.py "/path/to/TensorRT-Jet-QSParse" --check   # verify (exit 1 and a diff if anything differs)
```

Change `api.py`, `experimental.py`, `debug.py`, `_compat.py`, the docs, examples, benchmark and other tests here.

## Reporting a problem

In your [GitHub issue](https://github.com/jet-ai-projects/Jet-QSparse/issues), include the following.

- GPU (`nvidia-smi -L`) and driver version
- Python version and versions of torch, triton, nvidia-cutlass-dsl and flashinfer-python (`pip list`)
- Kernel family (`triton` or `cute`), head dimension, query and KV head counts, context lengths and batch
- Minimal reproduction script and its full output

## Development setup

```bash
git clone https://github.com/jet-ai-projects/Jet-QSparse.git
cd Jet-QSparse
pip install -e ".[cute,fp8-prefill,test]"
pip install pre-commit && pre-commit install      # optional: run the lint hooks on every commit
```

## Checks

```bash
pre-commit run --all-files            # whitespace, YAML / TOML / AST checks and ruff; CI runs the same hooks
pytest tests                          # needs a Blackwell GPU; TensorRT-LLM imports are blocked in every test
JQS_TEST_SHUFFLE=7 pytest tests       # the same tests in a random (seeded) order
python examples/decode_vs_reference.py
```

`tools/make_golden.py` records SHA-256 output digests from the TensorRT-LLM backend in the local, untracked
`tests/golden/golden.json`. `tests/test_golden.py` compares outputs from `tests/golden_cases.py` with those
digests. Use `JQS_GOLDEN=<file>` to select a different recording.

- For bit-exact changes, run `JQS_REQUIRE_GOLDEN=1 pytest tests/test_golden.py`. This makes a missing GPU, missing
  recording or recording from another stack a failure. The test also fails if it can't produce a recorded case.
- For changes that affect results, describe the difference in the pull request, pass the float64 reference tests
  (`tests/test_reference_paths.py`) and record new digests from a backend with the same change.
- For speed changes, run `python benchmarks/bench_decode.py` before and after and report the affected cells.

## Pull requests

- Keep each pull request focused. Explain the change, why it is needed and how you checked it.
- Use the NVIDIA SPDX header on every source file, including new files.
- Run the checks above. For kernel changes, include the golden-test result and benchmark numbers.
- Sign off each commit (`git commit -s`) to certify the
  [Developer Certificate of Origin](https://developercertificate.org/).

## License

By contributing, you agree that your contributions are licensed under the Apache License 2.0 ([LICENSE](LICENSE)).
