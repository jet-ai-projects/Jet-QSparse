# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The calibration-file loaders of the API (host code; runs on the CPU, and on the GPU too where there is one): the
key mean (the documented file schema, entries without a mean or with other transforms refused, a file rewritten at
the same path read again), the FP8 prefill scales, and the budget table (row / layer checks, out-of-range tables,
unreachable rho, the solver's notes as warnings, ``Budget.table``'s checks)."""
import json
import os

import pytest
import torch

pytest.importorskip("triton")

import jet_qsparse as jq  # noqa: E402
from jet_qsparse import experimental  # noqa: E402

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _mean_file(path, mu, layers=(3, 7, 11), **extra):
    """A key-mean file as ``docs/format.md`` shows it (``s`` / ``hadamard_seed`` None, ``rotate_v`` False)."""
    per = {o: {"mu": mu[o], "s": None, "hadamard_seed": None, "rotate_v": False, **extra} for o in range(len(layers))}
    torch.save({"attn_layers": list(layers), "per_layer": per, "notes": ""}, path)


@pytest.mark.parametrize("device", DEVICES)
def test_load_key_mean_reads_the_documented_schema(tmp_path, device):
    mu = torch.randn(3, 2, 128)
    f = tmp_path / "mean_sel.pt"
    _mean_file(f, mu)
    for path in (str(f), f):  # a str or a path-like
        xf = jq.load_key_mean(path, [3, 7, 11], 7, head_dim=128, num_kv_heads=2, device=device)
        assert xf.mean_only and torch.equal(xf.mu.cpu(), mu[1]) and xf.mu.device.type == device
    torch.save({"attn_layers": [3], "per_layer": {0: {"mu": mu[0]}}}, tmp_path / "plain.pt")  # only "mu"
    assert torch.equal(jq.load_key_mean(tmp_path / "plain.pt", [3], 3, head_dim=128, num_kv_heads=2,
                                        device=device).mu.cpu(), mu[0])


@pytest.mark.parametrize("entry", [{}, {"mu": None}, {"mu": None, "s": None, "hadamard_seed": None,
                                                     "rotate_v": False}])
def test_load_key_mean_needs_a_mean(tmp_path, entry):
    torch.save({"attn_layers": [3], "per_layer": {0: entry}}, tmp_path / "m.pt")
    with pytest.raises(ValueError, match="no key mean"):
        jq.load_key_mean(tmp_path / "m.pt", [3], 3, head_dim=128, num_kv_heads=2, device="cpu")


@pytest.mark.parametrize("extra", [{"hadamard_seed": 1}, {"s": torch.ones(2, 128)}, {"rotate_v": True},
                                   {"k_amax": torch.ones(2), "v_amax": torch.ones(2)}])
def test_load_key_mean_refuses_other_transforms(tmp_path, extra):
    mu = torch.randn(1, 2, 128)
    _mean_file(tmp_path / "x.pt", mu, layers=(3,), **extra)
    with pytest.raises(ValueError, match="not a key-mean file"):
        jq.load_key_mean(tmp_path / "x.pt", [3], 3, head_dim=128, num_kv_heads=2, device="cpu")


def test_load_key_mean_checks_the_layers(tmp_path):
    _mean_file(tmp_path / "m.pt", torch.randn(3, 2, 128))
    with pytest.raises(ValueError, match="wrong file for this model"):
        jq.load_key_mean(tmp_path / "m.pt", [3, 7], 7, head_dim=128, num_kv_heads=2, device="cpu")
    with pytest.raises(ValueError, match="not among the attention layers"):
        jq.load_key_mean(tmp_path / "m.pt", [3, 7, 11], 5, head_dim=128, num_kv_heads=2, device="cpu")


def test_a_file_rewritten_at_the_same_path_is_read_again(tmp_path):
    mu = torch.randn(3, 2, 128)
    f = tmp_path / "mean_sel.pt"
    _mean_file(f, mu)
    assert torch.equal(jq.load_key_mean(f, [3, 7, 11], 7, head_dim=128, num_kv_heads=2, device="cpu").mu, mu[1])
    assert torch.equal(experimental.load_layer_transform(f, [3, 7, 11], 7, head_dim=128, num_kv_heads=2,
                                                         device="cpu").mu, mu[1])
    _mean_file(f, mu + 100)
    assert torch.equal(jq.load_key_mean(f, [3, 7, 11], 7, head_dim=128, num_kv_heads=2, device="cpu").mu, mu[1] + 100)
    _mean_file(f, mu + 200)
    assert torch.equal(experimental.load_layer_transform(os.fspath(f), [3, 7, 11], 7, head_dim=128, num_kv_heads=2,
                                                         device="cpu").mu, mu[1] + 200)


def test_load_fp8_scales(tmp_path):
    f = tmp_path / "s.json"
    f.write_text(json.dumps({"q": [2.0, 4.0], "k": [1.0, 1.0], "v": [2.0, 0.5]}))
    assert jq.load_fp8_scales(str(f), [5, 9]) == {5: (2.0, 1.0, 2.0), 9: (4.0, 1.0, 0.5)}
    assert jq.load_fp8_scales(None, [5]) == {5: (1.0, 1.0, 1.0)}
    f.write_text(json.dumps({"q": [3.0, 4.0], "k": [1.0, 1.0], "v": [2.0, 0.5]}))
    with pytest.raises(ValueError, match="powers of two"):
        jq.load_fp8_scales(str(f), [5, 9])


def _table(path, tau, cap, meta=None):
    path.write_text(json.dumps({"tau": tau, "cap_tok": cap, "meta": meta or {}}))
    return path


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("rho", [None, 0.4, 0.6])
def test_load_budget_uniform_table(tmp_path, device, rho):
    """The release's tables (tau0 = 0.125 everywhere) give tau = 1 - rho in every head, exactly."""
    f = _table(tmp_path / "budget.json", [[0.125] * 6] * 4, [[0.5] * 6] * 4, {"layers": [3, 7, 11, 15]})
    want = torch.tensor(0.125 if rho is None else 1.0 - rho, dtype=torch.float32)
    for src in (str(f), f):
        b = jq.load_budget(src, rho, 2, device=device, attn_layers=[3, 7, 11, 15])
        assert b.kind == "table" and b.tau.device.type == device and b.tau.dtype == torch.float32
        assert torch.equal(b.tau.cpu(), want.expand(6)) and torch.equal(b.cap_tok.cpu(), torch.full((6,), 0.5))
    t0, c0 = torch.full((4, 6), 0.125), torch.full((4, 6), 0.5)
    assert torch.equal(jq.load_budget((t0, c0), rho, 2, device=device).tau.cpu(), want.expand(6))


def test_load_budget_checks_rows_and_layers(tmp_path):
    f = _table(tmp_path / "b.json", [[0.125] * 2] * 4, [[0.5] * 2] * 4, {"layers": [3, 7, 11, 15]})
    for bad in (-1, 4):
        with pytest.raises(ValueError, match="layer_ordinal"):
            jq.load_budget(f, 0.4, bad, device="cpu")
    with pytest.raises(TypeError):
        jq.load_budget(f, 0.4, 1.0, device="cpu")
    with pytest.raises(ValueError, match="attention layers"):  # a missing layer file: 3 rows for 4 layers
        jq.load_budget(f, 0.4, 0, device="cpu", attn_layers=[3, 7, 11])
    with pytest.raises(ValueError, match="model's are"):  # same count, other layers
        jq.load_budget(f, 0.4, 0, device="cpu", attn_layers=[3, 7, 11, 19])
    jq.load_budget(f, 0.4, 3, device="cpu", attn_layers=[15, 3, 11, 7])  # any order: rows ascend
    dup = _table(tmp_path / "d.json", [[0.125] * 2] * 4, [[0.5] * 2] * 4, {"layers": [3, 7, 15]})
    with pytest.raises(ValueError, match="meta.layers"):  # a duplicate payload id
        jq.load_budget(dup, 0.4, 0, device="cpu")
    with pytest.raises(ValueError, match="attention layers"):
        jq.load_budget((torch.full((3, 2), 0.125), torch.full((3, 2), 0.5)), 0.4, 0, device="cpu",
                       attn_layers=[3, 7, 11, 15])


@pytest.mark.parametrize("rho", [None, 0.5])
def test_load_budget_refuses_an_all_zero_table(tmp_path, rho):
    f = _table(tmp_path / "z.json", [[0.0] * 3] * 2, [[0.5] * 3] * 2)
    with pytest.raises(ValueError, match="every tau0 is 0" if rho is None else "not reachable"):
        jq.load_budget(f, rho, 0, device="cpu")


@pytest.mark.parametrize("tau,cap", [
    ([[0.1, float("nan")]], [[0.5, 0.5]]), ([[0.1, -0.1]], [[0.5, 0.5]]), ([[0.1, 1.0]], [[0.5, 0.5]]),
    ([[0.1, 0.1]], [[0.5, 0.0]]), ([[0.1, 0.1]], [[0.5, 1.5]]), ([[0.1, 0.1]], [[0.5, float("inf")]]),
    ([[]], [[]]),
])
def test_load_budget_refuses_out_of_range_tables(tmp_path, tau, cap):
    f = tmp_path / "t.json"
    f.write_text(json.dumps({"tau": tau, "cap_tok": cap}))
    with pytest.raises(ValueError):
        jq.load_budget(f, 0.4, 0, device="cpu")
    with pytest.raises(ValueError):
        jq.load_budget((torch.tensor(tau), torch.tensor(cap)), 0.4, 0, device="cpu")


def test_load_budget_warns_with_the_solver_notes(tmp_path):
    f = _table(tmp_path / "w.json", [[0.5] * 4], [[1.0] * 4])
    with pytest.warns(UserWarning, match="tau >= 0.95"):
        b = jq.load_budget(f, 0.01, 0, device="cpu")
    assert abs(float(b.tau.mean()) - 0.99) < 1e-6


def test_budget_table_checks():
    tau, cap = torch.full((4,), 0.2), torch.full((4,), 0.5)
    b = jq.Budget.table(tau.double(), cap)
    assert b.tau.dtype == torch.float32 and b.tau.is_contiguous()
    for t, c in ((tau, cap[:3]), (tau.view(2, 2), cap.view(2, 2)), (tau[:0], cap[:0]),
                 (torch.tensor([0.2, float("nan"), 0.2, 0.2]), cap), (torch.tensor([0.2, 1.0, 0.2, 0.2]), cap),
                 (tau, torch.tensor([0.5, 0.0, 0.5, 0.5])), (tau, torch.tensor([0.5, 2.0, 0.5, 0.5]))):
        with pytest.raises(ValueError):
            jq.Budget.table(t, c)
