# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``FP8Prefill``'s step bookkeeping (host code; runs on the CPU with the arena on the CPU and the kernel entry points
recorded instead of launched): one step at a time, a schedule checked as a whole before any chunk is admitted (a
rejected one leaves the arena and the requests unchanged), a cancelled step undone, a request released during a step,
and ``store`` reading only the step's context rows when given the step's full tensors."""
import pytest
import torch

pytest.importorskip("triton")

import jet_qsparse as jq  # noqa: E402
from jet_qsparse import api  # noqa: E402
from jet_qsparse import kernels as K  # noqa: E402
from jet_qsparse import prefill_fp8 as P  # noqa: E402

KV, D, H = 2, 128, 8
I32 = torch.int32


@pytest.fixture
def make(monkeypatch):
    monkeypatch.setattr(api, "_require_flashinfer", lambda what: None)
    made = []

    def _make(lens, pages=128):
        f = jq.FP8Prefill({0: (KV, D)}, pages, {0: (2.0, 1.0, 2.0)}, device="cpu")
        for i, n in enumerate(lens):
            f.add_request(i, n)
        made.append(f)
        return f

    yield _make
    for f in made:
        f.arena._final = True  # no JQS_FP8_SUMMARY line at exit


@pytest.fixture
def calls(monkeypatch):
    got = []
    monkeypatch.setattr(P, "jqs_fp8_store", lambda *a, **k: got.append(("store", a, k)))
    monkeypatch.setattr(P, "jqs_prefill_attention_fp8", lambda *a, **k: got.append(("fp8", a, k)))
    monkeypatch.setattr(K, "jqs_prefill_attention_fmha", lambda *a, **k: got.append(("fmha", a, k)))
    return got


def _state(f):
    """Everything a rejected call must leave as it was."""
    a = f.arena
    st = {r: (s.mode, list(s.pages), s.written, s.stored, s.step_start, s.step_end, s.step_finish, s.step_demote)
          for r, s in a._req.items()}
    reqs = {r: (x.context_current_position, x.context_remaining_length) for r, x in f._req.items()}
    return list(a._free), st, dict(a.stats), reqs, f._step, f._plan, f._cached


def _rows(chunks, extra=0):
    """The step's tensors: its context rows in chunk order (``req_idx`` = index in the chunks), then ``extra``
    generation rows whose batch rows lie past the chunks."""
    n = sum(c for _, c in chunks)
    k = torch.randn(n + extra, KV, D).to(torch.bfloat16)
    req = torch.cat([torch.full((c,), j, dtype=I32) for j, (_, c) in enumerate(chunks)]
                    + [torch.arange(len(chunks), len(chunks) + extra, dtype=I32)])
    pos = torch.zeros(n + extra, dtype=torch.int64)
    return k, k.clone(), req, pos


def _pool():
    sb = jq.slot_bytes(KV, D)
    u8 = torch.zeros((8, sb), dtype=torch.uint8)
    return K.JQSPool(u8, u8.view(torch.float32), sb, KV, D)


def test_the_engine_schedule(make, calls):
    """Two requests in two chunked steps: each store covers exactly the step's context rows even when given its
    generation rows too, and the arena ends empty."""
    f = make([6000, 1500])
    for chunks in ([(0, 4096), (1, 1500)], [(0, 1904)]):
        n = sum(c for _, c in chunks)
        plan = f.begin_step(chunks)
        assert plan is not None and plan.fp8_ids == list(range(len(chunks))) and plan.nctx_tok == n
        for extra in (0, 12):
            f.store(0, plan, *_rows(chunks, extra))
            assert calls[-1][0] == "store" and calls[-1][1][7] == n
        f.end_step(plan)
    assert not f._req and not f.arena._req and f.arena.free_pages == 128
    assert (f.arena.stats["fp8"], f.arena.stats["released"], f.arena.stats["errors"]) == (2, 2, 0)


STORE_BAD = {
    "v unlike k": lambda a: (a[0], a[1][:-1], a[2], a[3]),
    "another KV head count": lambda a: (torch.zeros(a[0].shape[0], KV + 1, D, dtype=torch.bfloat16),) * 2 + a[2:],
    "another head dim": lambda a: (torch.zeros(a[0].shape[0], KV, 2 * D, dtype=torch.bfloat16),) * 2 + a[2:],
    "too few rows": lambda a: (a[0][:-1], a[1][:-1], a[2][:-1], a[3][:-1]),
    "a short req_idx": lambda a: (a[0], a[1], a[2][:-1], a[3]),
    "an int64 req_idx": lambda a: (a[0], a[1], a[2].long(), a[3]),
    "float positions": lambda a: (a[0], a[1], a[2], a[3].float()),
}


@pytest.mark.parametrize("case", list(STORE_BAD))
def test_store_checks_its_tensors(case, make, calls):
    f = make([300])
    plan = f.begin_step([(0, 128)])
    with pytest.raises(ValueError):
        f.store(0, plan, *STORE_BAD[case](_rows([(0, 128)])))
    assert not calls


def test_one_step_at_a_time(make, calls):
    f = make([300, 200])
    rows = _rows([(0, 128)])
    plan = f.begin_step([(0, 128)])
    with pytest.raises(RuntimeError, match="previous step is open"):
        f.begin_step([(1, 64)])
    f.end_step(plan)
    with pytest.raises(RuntimeError, match="no open step"):
        f.end_step(plan)  # a second end_step would advance the same chunk again
    with pytest.raises(RuntimeError, match="no open step"):
        f.store(0, plan, *rows)
    assert (f._req[0].context_current_position, f._req[0].context_remaining_length) == (128, 172)
    plan_b = f.begin_step([(1, 64)])
    with pytest.raises(ValueError, match="not the open step's"):
        f.end_step(plan)  # a stale plan
    with pytest.raises(ValueError, match="not the open step's"):
        f.store(0, plan, *rows)
    q = torch.zeros(64, H, D, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="not the open step's"):
        f.attention(0, plan, q, sm_scale=0.1, output=torch.empty_like(q), pool=_pool(),
                    block_table=torch.zeros(1, 4, dtype=I32))
    assert not calls and f._plan is plan_b
    f.end_step()  # None: the open step
    assert f._req[0].context_current_position == 128 and f._req[1].context_current_position == 64


@pytest.mark.parametrize("chunks,exc", [
    ([(0, 44), (99, 10)], KeyError),  # an unknown request after an admissible chunk
    ([(0, 64), (0, 64)], ValueError),  # a request twice
    ([(0, 173)], ValueError),  # past the remaining prompt (172)
    ([(1, 0)], ValueError),
    ([(1, -5)], ValueError),
])
def test_a_rejected_schedule_changes_nothing(make, calls, chunks, exc):
    f = make([300, 200])
    f.end_step(f.begin_step([(0, 128)]))
    before = _state(f)
    with pytest.raises(exc):
        f.begin_step(chunks)
    assert _state(f) == before
    with pytest.raises(ValueError, match="num_tokens"):
        f.begin_step([(1, 64)], num_tokens=10)
    assert _state(f) == before
    f.end_step(f.begin_step([(0, 172), (1, 200)]))  # the schedule still runs
    assert not f._req and f.arena.stats["errors"] == 0


def test_cancel_step_then_readmit(make, calls):
    f, fresh = make([300, 200]), make([300, 200])
    f.begin_step([(0, 128), (1, 64)])
    f.cancel_step()
    assert f._step is None and [(r.context_current_position, r.context_remaining_length)
                                for r in f._req.values()] == [(0, 300), (0, 200)]
    plan, want = f.begin_step([(0, 128), (1, 64)]), fresh.begin_step([(0, 128), (1, 64)])
    assert plan.fp8_ids == want.fp8_ids == [0, 1] and torch.equal(plan.fbt, want.fbt)
    assert (plan.host_cached, plan.host_lens) == (want.host_cached, want.host_lens)
    f.end_step(plan)
    fresh.end_step(want)
    assert _state(f)[:2] == _state(fresh)[:2] and f.arena.stats["errors"] == f.arena.stats["rewound"] == 0
    f.cancel_step()  # no open step: a no-op


def test_a_request_released_during_its_step(make, calls):
    f = make([300, 200])
    plan = f.begin_step([(0, 128), (1, 64)])
    f.release(1)
    f.end_step(plan)
    assert list(f._req) == [0] and f._req[0].context_current_position == 128 and f.arena.view(1) is None


def test_a_request_released_during_its_fallback_step(make, calls):
    f = make([300, 300], pages=1)  # one page: both prompts fall back to the FMHA prefill
    plan = f.begin_step([(0, 300), (1, 300)])
    assert plan is None
    f.release(0)  # its rows are still in this step's tensors: the step's attention runs as planned
    q = torch.zeros(600, H, D, dtype=torch.bfloat16)
    f.attention(0, plan, q, sm_scale=0.1, output=torch.empty_like(q), pool=_pool(),
                block_table=torch.zeros(2, 4, dtype=I32))
    (name, args, kw), = calls
    want = K.JQSFmhaPlan([300, 300], [0, 0], "cpu")
    assert name == "fmha" and [(g["r0"], g["r1"], g["pages"]) for g in args[4].groups] == [
        (g["r0"], g["r1"], g["pages"]) for g in want.groups]
    f.end_step(plan)
    assert not f._req and f._cached is None


def test_add_request_checks(make):
    f = make([300])
    with pytest.raises(ValueError, match="already"):
        f.add_request(0, 10)
    with pytest.raises(ValueError, match="at least 1 token"):
        f.add_request(1, 0)


def test_an_empty_step_and_the_fmha_fallback(make, calls):
    f = make([300], pages=1)  # one page: the 300-token request falls back to the FMHA prefill
    plan = f.begin_step([])
    assert plan is None
    q = torch.zeros(0, H, D, dtype=torch.bfloat16)
    f.store(0, plan, *_rows([]))
    f.attention(0, plan, q, sm_scale=0.1, output=torch.empty_like(q), pool=_pool(),
                block_table=torch.zeros(0, 4, dtype=I32))
    f.end_step(plan)
    assert not calls
    plan = f.begin_step([(0, 300)])
    assert plan is None and f.arena.view(0).mode == "fallback"
    q = torch.zeros(300 + 5, H, D, dtype=torch.bfloat16)  # + generation rows, not touched
    out = torch.empty_like(q)
    bt = torch.zeros(1, 4, dtype=I32)
    for bad in (dict(q=q[:299], output=out[:299]), dict(output=out[:300]), dict(block_table=bt[:0])):
        with pytest.raises(ValueError):
            f.attention(0, plan, **{**dict(q=q, sm_scale=0.1, output=out, pool=_pool(), block_table=bt), **bad})
    assert not calls
    f.attention(0, plan, q, sm_scale=0.1, output=out, pool=_pool(), block_table=bt)
    (name, args, kw), = calls
    assert name == "fmha" and args[0] is q and torch.equal(args[3], torch.zeros(1, dtype=I32))
    assert isinstance(args[4], K.JQSFmhaPlan) and kw["output"] is out
    f.end_step(plan)
    assert not f._req
