# Copyright (c) 2022-2026 T-Head (Shanghai) Semiconductor Co., Ltd.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

"""Dense K64 step fold. No dependency on a serving framework."""
import importlib
import itertools
import os
import subprocess
import sys
import unittest

import torch


_STATE_DTYPES = (torch.bfloat16, torch.float32)


def _case(t, sliding=False, norm=False, heads=3, batch=4, layers=2, dtype=torch.bfloat16):
    torch.manual_seed(8400 + t)
    h, b, n, width = heads, batch, batch + 3, heads * 256
    rows = b * t

    def rand(*shape, dtype=torch.bfloat16):
        return torch.randn(*shape, device="cuda", dtype=dtype)

    def fp(*shape):
        return rand(*shape, dtype=torch.float32)

    def ring(dim):
        return torch.full((layers, n, h, 16, dim), float("nan"), device="cuda")

    state = dict(
        recurrent_state=rand(layers, n, h, 128, 64, dtype=dtype) * 0.125,
        d_cache=ring(128), k_cache=ring(64), g_cache=ring(64),
        pending_lens=torch.zeros(layers, n, h, dtype=torch.int32, device="cuda"),
    )
    slots = torch.arange(1, b+1, device="cuda").flip(0)
    record = torch.arange(b, device="cuda", dtype=torch.int32).roll(2)
    scratch = torch.arange(b, device="cuda", dtype=torch.int32).roll(1)
    conv = rand(layers, n, 3, width)
    if sliding:
        win = rand(layers, b+1, t+2, width).unfold(2, 3, 1).transpose(-1, -2)
    else:
        win = rand(layers, b+1, t, 3, width)
    args = []
    for layer in range(layers):
        args.append(dict(
            **{k: v[layer] for k, v in state.items()},
            mixed_qkv=rand(rows, width+8)[:, :width],
            g=rand(rows, h*64+4)[:, :h*64],
            beta=rand(rows, h+2)[:, :h],
            conv_weight=fp(width, 4)*0.45,
            A_log=fp(h)*0.25, dt_bias=fp(h, 64)*0.45-2.2,
            conv_state=conv[layer], intermediate_conv_window=win[layer],
            ssm_state_indices=slots, record_indices=record, intermediate_state_indices=scratch,
            cu_seqlens=torch.arange(b+1, device="cuda", dtype=torch.int32)*t,
            lower_bound=-4.5,
            onorm_gate=rand(rows, h*128+4)[:, :h*128] if norm else None,
            onorm_weight=1+0.1*fp(128) if norm else None,
            onorm_eps=1.e-5 if norm else None,
        ))
    return state, args, conv, win


def _reference(x, initial, history, t):
    # FP64 recurrent oracle. Never reconstruct the reference from device D/K.
    b, h = initial.shape[:2]
    def cpu(name):
        return x[name].cpu().double()

    def unit(v):
        return v * torch.rsqrt(v.square().sum(-1, True)+1.e-6)

    raw = torch.cat((history, cpu("mixed_qkv").view(b, t, -1)), 1)
    beta = cpu("beta").view(b, t, h).sigmoid()
    decay = x["lower_bound"] * torch.sigmoid(
        (cpu("g").view(b, t, h, 64)+cpu("dt_bias")) * cpu("A_log").exp()[:, None]
    )
    st = initial
    outs, states, ds, ks, windows = [], [], [], [], []
    for j in range(t):
        y = torch.nn.functional.silu((raw[:, j:j+4]*cpu("conv_weight").T).sum(1))
        q, k, v = y.split((h*64, h*64, h*128), -1)
        q, k = unit(q.view(b, h, 64))*0.125, unit(k.view(b, h, 64))
        st = st*decay[:, j, :, None, :].exp()
        d = (v.view(b, h, 128)-(st@k.unsqueeze(-1)).squeeze(-1))*beta[:, j, :, None]
        st = st+d.unsqueeze(-1)*k.unsqueeze(-2)
        out = (st@q.unsqueeze(-1)).squeeze(-1)
        if x["onorm_gate"] is not None:
            out = out*torch.rsqrt(out.square().mean(-1, True)+x["onorm_eps"])
            out = out*cpu("onorm_weight")*cpu("onorm_gate").view(b,t,h,128)[:, j].sigmoid()
        outs.append(out)
        states.append(st.to(x["recurrent_state"].dtype).double())
        ds.append(d)
        ks.append(k)
        windows.append(raw[:, j+1:j+4])
    return (torch.stack(outs, 1), torch.stack(states, 1), torch.stack(windows, 1),
            torch.stack(ds, 2), torch.stack(ks, 2), decay.transpose(1, 2))


def _close(got, ref, limit=0.004):
    got = got.cpu().double()
    assert got.shape == ref.shape and torch.isfinite(got).all()
    assert (got-ref).norm() <= limit * ref.norm().clamp_min(1.e-10)
    assert (got-ref).abs().max() <= .015 * ref.abs().max().clamp_min(1.e-10)


def _run_steps(t, sliding, norm, dtype):
    from pla.decode import kda_replayssm_sglang as api
    state, args, conv, win = _case(t, sliding, norm, dtype=dtype)
    h_limit = 1.e-5 if dtype == torch.float32 else .002
    slots = args[0]["ssm_state_indices"]
    record = args[0]["record_indices"]
    indices = torch.empty_like(record)
    scratch = args[0]["intermediate_state_indices"]
    h = state["recurrent_state"]
    golden = h.cpu().double()
    saved_conv = conv.cpu().double()
    row = torch.arange(slots.numel())
    for it in range(4):
        cpu_slots = slots.cpu()
        cpu_record = record.cpu()
        a = torch.tensor([0, 1, t-1, t], dtype=torch.int32).roll(it)
        step = (a.long()-1).clamp_min(0)
        for layer, x in enumerate(args):
            ref, hs, ws, d, k, g = _reference(
                x, golden[layer, cpu_slots], saved_conv[layer, cpu_record], t
            )
            o = api.kda_step_fold_verify(**x, commit_indices=indices)
            _close(o.view_as(ref), ref)
            _close(h[layer, slots], golden[layer, cpu_slots], h_limit)
            assert not state["pending_lens"][layer].count_nonzero()
            assert torch.equal(win[layer, scratch].cpu().double(), ws)
            for key, expected in (("d_cache", d), ("k_cache", k), ("g_cache", g)):
                _close(x[key][record, :, :t], expected, .001)
                # Poison rejected records without corrupting the repair tag or
                # the low parts belonging to the accepted prefix.
                half = x[key].shape[2] // 2
                for i, count in enumerate(a.tolist()):
                    x[key][record[i], :, count:half].fill_(float("nan"))
                    if key != "g_cache":
                        x[key][record[i], :, half + count:].fill_(float("nan"))
            active = a > 0
            golden[layer, cpu_slots[active]] = hs[row, step][active]
            saved_conv[layer, cpu_record[active]] = ws[row, step][active]
            for key in ("mixed_qkv", "g", "beta"):
                x[key].normal_()
        api.kda_step_fold_commit(
            pending_lens=state["pending_lens"], commit_indices=indices,
            accept_lens=a.cuda(), spec_len=t, conv_state=conv, intermediate_conv_window=win,
            last_correct_step_indices=(a-1).long().cuda(), intermediate_state_indices=scratch,
        )
        assert torch.equal(saved_conv, conv.cpu().double())
        slots.copy_(slots.roll(1))
        record.copy_(record.roll(1))
    selected = torch.cat((slots, slots[:1], slots.new_tensor([-1])))
    selected_rec = torch.cat((record, record[:1], record.new_tensor([-1])))
    api.kda_step_fold_materialize(**state, state_batch_indices=selected,
                                  export_record_indices=selected_rec)
    _close(h, golden, h_limit)
    snapshot = h.clone()
    api.kda_step_fold_materialize(**state, state_batch_indices=selected,
                                  export_record_indices=selected_rec)
    assert torch.equal(snapshot, h) and not state["pending_lens"].count_nonzero()


def _check_bypass(namespace):
    # The extension snapshots PLA_BYPASS_EXEC at import, before the first call.
    env = dict(os.environ, PLA_BYPASS_EXEC="1",
               PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    subprocess.run(
        [sys.executable, "-B", "-c",
         "from test_kda_step_fold import _bypass_worker; _bypass_worker()", namespace],
        cwd=os.path.dirname(os.path.abspath(__file__)), env=env, check=True, timeout=120,
    )


def _bypass_worker():
    api = importlib.import_module(sys.argv[1])
    os.environ["PLA_BYPASS_EXEC"] = "0"
    state, (x,), conv, win = _case(2, heads=1, batch=1, layers=1)
    for name in ("d_cache", "k_cache", "g_cache"):
        state[name].zero_()
    pending = state["pending_lens"].fill_(1)
    indices = torch.ones_like(x["record_indices"])
    out = conv.new_full((1, 2, 1, 128), -7)
    watched = (*state.values(), conv, win, indices, out)
    before = [t.clone() for t in watched]
    assert api.kda_step_fold_verify(**x, out=out, commit_indices=indices) is out
    rollback = {}
    if hasattr(api._C, "conv_window_scatter"):
        rollback = dict(conv_state=conv, intermediate_conv_window=win,
                        last_correct_step_indices=torch.ones_like(indices),
                        intermediate_state_indices=x["intermediate_state_indices"])
    api.kda_step_fold_commit(pending_lens=pending, commit_indices=indices,
                             accept_lens=torch.full_like(indices, 2), spec_len=2, **rollback)
    api.kda_step_fold_materialize(**state, state_batch_indices=x["ssm_state_indices"],
                                  commit_indices=indices)
    for actual, expected in zip(watched, before):
        assert torch.equal(actual, expected)


def _check_commit_aliases(case, api, *, rollback):
    # The length or index vector may be a view of the destination, even
    # through a different dtype. A rejected commit must not roll back conv.
    indices = torch.tensor([1, 0], device="cuda", dtype=torch.int32)
    lengths = torch.tensor([1, 2], device="cuda", dtype=torch.int32)
    conv = torch.zeros(1, 2, 3, 256, device="cuda", dtype=torch.bfloat16)
    kwargs = {}
    if rollback:
        kwargs = dict(conv_state=conv, last_correct_step_indices=lengths - 1,
                      intermediate_state_indices=indices.clone(),
                      intermediate_conv_window=conv.new_ones((1, 2, 4, 3, 256)))
    shape = (1, 2, 1) if rollback else (2, 1)
    for name in ("accept_lens", "commit_indices"):
        for dtype in (torch.int32, torch.int64):
            with case.subTest(buffer=name, dtype=dtype, rollback=rollback):
                inputs = dict(commit_indices=indices, accept_lens=lengths)
                alias = inputs[name].to(dtype).clone()
                inputs[name] = alias
                pending = alias.view(torch.int32)[-2:].view(shape)
                before = pending.clone()
                with case.assertRaisesRegex(RuntimeError, "pending must not overlap " + name):
                    api.kda_step_fold_commit(pending_lens=pending, spec_len=4, **inputs, **kwargs)
                case.assertTrue(torch.equal(pending, before))
                case.assertFalse(conv.count_nonzero())

    # The strided input spans the destination but reads only outside it.
    buf = indices.new_tensor([1, 0, 0, 2])
    api.kda_step_fold_commit(pending_lens=buf[1:3].view(shape), commit_indices=indices,
                             accept_lens=buf[::3], spec_len=4, **kwargs)
    case.assertEqual(buf.tolist(), [1, 2, 1, 2])
    if rollback:
        case.assertTrue((conv == 1).all())


def _check_padding_commit(api, *, rollback):
    state, args, conv, win = _case(4, batch=6)
    x = args[0]
    # Row 1 aliases a live record. Row 2 has stale records with a pending
    # prefix. The remaining invalid rows exercise the other VERIFY guards.
    x["ssm_state_indices"][1:3] = -1
    record = x["record_indices"]
    record.copy_(record.new_tensor([0, 0, 2, 3, -1, 5]))
    scratch = x["intermediate_state_indices"]
    scratch[3] = -1
    pending = state["pending_lens"]
    pending[:, 2:] = 2
    expected = pending.clone()
    expected[:, 0] = 3
    saved_conv = conv.clone()
    original = record.clone()
    indices = torch.zeros_like(record)
    for layer in args:
        layer["cu_seqlens"][-1] += 1
        out = api.kda_step_fold_verify(**layer, commit_indices=indices)
        assert not out[:, 4:].count_nonzero()
    assert indices.tolist() == [0, -1, -1, -1, -1, -1]
    assert torch.equal(record, original)
    counts = record.new_tensor([3, 0, 4, 3, 1, 2])
    kwargs = {}
    if rollback:
        saved_conv[:, 0] = win[:, scratch[0], 2]
        kwargs = dict(conv_state=conv, intermediate_conv_window=win,
                      last_correct_step_indices=counts - 1, intermediate_state_indices=scratch)
    api.kda_step_fold_commit(pending_lens=pending, commit_indices=indices,
                             accept_lens=counts, spec_len=4, **kwargs)
    assert torch.equal(pending, expected)
    assert torch.equal(conv, saved_conv)

    # Rows 3 and 5 have valid H and record slots but failed VERIFY. Their
    # records still contain NaNs and their old pending lengths must survive.
    slots = x["ssm_state_indices"]
    h = state["recurrent_state"]
    before = h.clone()
    api.kda_step_fold_materialize(**state, state_batch_indices=slots, commit_indices=indices)
    expected[:, 0] = 0
    assert torch.equal(pending, expected)
    assert torch.isfinite(h).all()
    assert not torch.equal(h[:, slots[0]], before[:, slots[0]])
    before[:, slots[0]] = h[:, slots[0]]
    assert torch.equal(h, before)


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability() == (8, 9),
    "TC02 required",
)
class TestKdaStepFold(unittest.TestCase):
    def _require_fp64_repair(self):
        from pla.decode import kda_replayssm_sglang as api

        if not api._C._kda_step_fold_fp64_repair:
            self.skipTest("requires a build with PLA_KDA_NATIVE_FP64_REPAIR=1")

    def test_repair_mode(self):
        from pla.decode import kda_replayssm_sglang as api

        # A saturated update selects the repair path only in a protected
        # build. The next ordinary window must reset any prior tag.
        for dtype in _STATE_DTYPES:
            with self.subTest(dtype=dtype):
                _, x, (q, k, _) = self._undamped_window(dtype, 2, 1)
                x["recurrent_state"].fill_(2**26)
                x["beta"].fill_(20)
                q.fill_(1)
                k.fill_(1)
                tag = x["g_cache"][0, 0, x["g_cache"].size(2)//2, 0]
                tag.fill_(1.)
                out = api.kda_step_fold_verify(**x)
                self.assertTrue(torch.isfinite(out).all())
                self.assertEqual(tag.item(), float(api._C._kda_step_fold_fp64_repair))
                x["mixed_qkv"].zero_()
                x["beta"].zero_()
                api.kda_step_fold_verify(**x)
                self.assertEqual(tag.item(), 0.)

    def test_kda_step_fold(self):
        for t in range(2, 9):
            for sliding, norm in ((False, False), (True, True)):
                for dtype in _STATE_DTYPES:
                    with self.subTest(t=t, sliding=sliding, norm=norm, dtype=dtype):
                        _run_steps(t, sliding, norm, dtype)

    def test_bypass_preserves_buffers(self):
        _check_bypass("pla.decode.kda_replayssm_sglang")

    def test_commit_skips_unverified_rows(self):
        from pla.decode import kda_replayssm_sglang as api
        _check_padding_commit(api, rollback=True)

    def test_commit_rejects_pending_aliases(self):
        from pla.decode import kda_replayssm_sglang as api
        for rollback in (False, True):
            _check_commit_aliases(self, api, rollback=rollback)

    def test_conv_rollback_uses_verify_scratch(self):
        from pla.decode import kda_replayssm_sglang as api

        state, (x,), conv, win = _case(4, batch=2, heads=1, layers=1)
        scratch = x["intermediate_state_indices"]
        self.assertEqual(scratch.tolist(), [1, 0])
        indices = torch.empty_like(x["record_indices"])
        api.kda_step_fold_verify(**x, commit_indices=indices)
        before = conv.clone()
        args = dict(pending_lens=state["pending_lens"], commit_indices=indices,
                    accept_lens=torch.ones_like(indices), spec_len=4, conv_state=conv,
                    intermediate_conv_window=win, last_correct_step_indices=torch.zeros_like(indices))
        with self.assertRaisesRegex(ValueError, "intermediate_state_indices"):
            api.kda_step_fold_commit(**args)
        self.assertTrue(torch.equal(conv, before))
        self.assertFalse(state["pending_lens"].count_nonzero())

        api.kda_step_fold_commit(**args, intermediate_state_indices=scratch)
        # The first accepted token replaces the oldest entry in each history.
        record = x["record_indices"]
        expected = before.clone()
        expected[:, record, :2] = before[:, record, 1:]
        expected[0, record, 2] = x["mixed_qkv"][::4]
        self.assertTrue(torch.equal(conv, expected))
        self.assertTrue((state["pending_lens"][:, record] == 1).all())

    def test_step_graph_and_padding(self):
        for dtype in _STATE_DTYPES:
            with self.subTest(dtype=dtype):
                self._graph_and_padding(dtype)

    def _graph_and_padding(self, dtype):
        from pla.decode import kda_replayssm_sglang as api
        state, (x,), _, _ = _case(4, sliding=True, layers=1, dtype=dtype)
        slots = x["ssm_state_indices"]
        record = x["record_indices"]
        indices = torch.empty_like(record)
        x["out"] = torch.empty(1, 16, 3, 128, device="cuda", dtype=torch.bfloat16)
        stream = torch.cuda.Stream()
        counts = torch.zeros(4, dtype=torch.int32, device="cuda")
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            def call():
                api.kda_step_fold_verify(**x, commit_indices=indices)
                api.kda_step_fold_commit(pending_lens=state["pending_lens"],
                                         commit_indices=indices, accept_lens=counts, spec_len=4)
            call()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                call()
            old = x["recurrent_state"].clone()
            # Turn a live row into padding after capture, keeping its record valid.
            last_slot = slots[-1].clone()
            slots[-1] = -1
            counts.copy_(torch.tensor([0, 2, 4, 4], device="cuda"))
            graph.replay()
            assert torch.equal(x["recurrent_state"], old)
            assert indices[-1].item() == -1
            assert not state["pending_lens"][:, record[-1]].count_nonzero()
            counts.zero_()
            graph.replay()
            assert not x["out"][0, -4:].count_nonzero()
            assert torch.equal(x["recurrent_state"][slots[0]], old[slots[0]])
            assert not torch.equal(x["recurrent_state"][slots[1]], old[slots[1]])
            assert torch.equal(x["recurrent_state"][-1], old[-1])
            assert not state["pending_lens"].count_nonzero()
            slots[-1] = last_slot
            counts[-1] = 1
            graph.replay()
            assert torch.equal(indices, record)
            assert (state["pending_lens"][:, record[-1]] == 1).all()
        torch.cuda.synchronize()

    def test_bad_step_layout_and_legacy_symbols(self):
        from pla.decode import kda_replayssm_sglang as api
        assert callable(api.fused_kda_decode_mtp_dspark)
        assert callable(api.commit_kda_replayssm_after_verify)
        _, (x,), _, _ = _case(4, layers=1)
        for name, bad in (("recurrent_state", x["recurrent_state"].half()),
                          ("k_cache", x["g_cache"]),
                          ("d_cache", x["d_cache"].bfloat16()),
                          ("pending_lens", x["pending_lens"].long()),
                          ("commit_indices", x["record_indices"]),
                          ("commit_indices", x["record_indices"].long()),
                          ("commit_indices", x["record_indices"][:1].clone()),
                          ("intermediate_conv_window", x["intermediate_conv_window"][:, :2])):
            with self.assertRaises(RuntimeError):
                api.kda_step_fold_verify(**{**x, name: bad})

    def test_bs32_matches_native_verify(self):
        for dtype in _STATE_DTYPES:
            with self.subTest(dtype=dtype):
                self._bs32_matches_native_verify(dtype)

    def _bs32_matches_native_verify(self, dtype):
        from pla.decode import kda_replayssm_sglang as api

        b, h, t = 32, 12, 8
        state, (x,), _, _ = _case(t, heads=h, batch=b, layers=1, dtype=dtype)
        widths = (h*64, h*64, h*128)
        q, k, v = (y.view(1, b*t, h, -1) for y in x["mixed_qkv"].split(widths, -1))
        wq, wk, wv = x["conv_weight"].split(widths, 0)
        cq, ck, cv = (y.transpose(-1, -2) for y in x["conv_state"].split(widths, -1))
        iq, ik, iv = (y.transpose(-1, -2) for y in x["intermediate_conv_window"].split(widths, -1))
        slots = x["ssm_state_indices"]
        x["record_indices"] = slots
        native = api.fused_kda_decode_mtp_dspark(
            x_q=q, x_k=k, x_v=v, w_q=wq, w_k=wk, w_v=wv, cs_q=cq, cs_k=ck, cs_v=cv,
            g=x["g"].view(1, b*t, h, 64), beta=x["beta"].view(1, b*t, h),
            A_log=x["A_log"], dt_bias=x["dt_bias"], recurrent_state=x["recurrent_state"],
            intermediate_state_indices=x["intermediate_state_indices"],
            intermediate_conv_q=iq, intermediate_conv_k=ik, intermediate_conv_v=iv,
            ssm_state_indices=slots, cu_seqlens=x["cu_seqlens"], lower_bound=x["lower_bound"],
            replayssm_rawv=torch.empty_like(x["d_cache"], dtype=torch.bfloat16),
            replayssm_rawk=torch.empty_like(x["k_cache"], dtype=torch.bfloat16),
            replayssm_g=torch.empty_like(x["g_cache"]),
            replayssm_beta=x["g_cache"].new_empty(x["g_cache"].shape[:-1]),
        )
        indices = torch.empty_like(slots, dtype=torch.int32)
        first = api.kda_step_fold_verify(**x, commit_indices=indices)
        _close(first, native.cpu().double())
        counts = torch.arange(b, dtype=torch.int32, device="cuda") % (t+1)
        api.kda_step_fold_commit(
            pending_lens=state["pending_lens"], commit_indices=indices,
            accept_lens=counts, spec_len=t,
        )
        saved = {name: v.clone() for name, v in state.items()}
        api.kda_step_fold_materialize(**saved, state_batch_indices=slots, commit_indices=indices)
        for name in ("mixed_qkv", "beta", "g"):
            x[name].normal_()
        fused = api.kda_step_fold_verify(**x)
        self.assertTrue(torch.equal(state["recurrent_state"], saved["recurrent_state"]))
        reference = api.kda_step_fold_verify(**{**x, **{k: v[0] for k, v in saved.items()}})
        self.assertTrue(torch.equal(fused, reference))

    def test_verify_rejects_physical_aliases_before_writes(self):
        from pla.decode import kda_replayssm_sglang as api

        state, (x,), conv, win = _case(6, heads=1, batch=1, layers=1)
        # DLPack produces distinct StorageImpls for the same device addresses.
        wrap = torch.utils.dlpack.from_dlpack
        scratch = x["intermediate_state_indices"]
        h = x["recurrent_state"][1:3].flatten()
        window = x["intermediate_conv_window"]
        cases = (
            ("out", x["conv_state"][0].view(1, 6, 1, 128)),
            ("out", wrap(x["d_cache"]).view(torch.bfloat16).flatten()[2:770].view(1, 6, 1, 128)),
            ("intermediate_conv_window", h[:6*3*256].view(1, 6, 3, 256)),
            ("intermediate_conv_window",
             x["d_cache"].view(torch.bfloat16).flatten()[:6*3*256].view(1, 6, 3, 256)),
            ("pending_lens", window.view(torch.int32).flatten()[:4].view(4, 1)),
            ("d_cache", wrap(h).view(torch.float32).view_as(x["d_cache"])),
            ("g_cache", wrap(x["k_cache"])),
            ("commit_indices", wrap(scratch)),
            ("commit_indices", wrap(x["pending_lens"]).flatten()[:1]),
        )
        watched = (*state.values(), conv, win, scratch)
        before = [a.clone() for a in watched]
        for name, view in cases:
            with self.subTest(name=name, shape=view.shape):
                with self.assertRaisesRegex(RuntimeError, "overlap"):
                    api.kda_step_fold_verify(**{**x, name: view})
        for actual, expected in zip(watched, before):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)

    def test_pitched_state_allows_gaps_but_rejects_partial_overlap(self):
        from pla.decode import kda_replayssm_sglang as api

        state, args, _, _ = _case(4, heads=1, batch=1, layers=2, dtype=torch.float32)
        x = args[0]
        page, gap = 128 * 64, state["d_cache"].numel()
        raw = torch.zeros(2, 4, page + gap, device="cuda")
        h = raw[..., :page].view_as(state["recurrent_state"])
        state["recurrent_state"], x["recurrent_state"] = h, h[0]
        # The last 16 bytes of an occupied slot must not be used by out or D.
        def output(start):
            return raw[0, 1, start:start+256].view(torch.bfloat16).view(1, 4, 1, 128)

        with self.assertRaisesRegex(RuntimeError, "overlap"):
            api.kda_step_fold_verify(**x, out=output(page-4))
        out = output(page)
        self.assertIs(api.kda_step_fold_verify(**x, out=out), out)
        self.assertTrue(torch.isfinite(out).all())

        def materialize(start):
            d = raw[1, 2, start:start+gap].view_as(state["d_cache"])
            api.kda_step_fold_materialize(
                **{**state, "d_cache": d}, state_batch_indices=x["ssm_state_indices"],
                export_record_indices=x["record_indices"])

        with self.assertRaisesRegex(RuntimeError, "overlap"):
            materialize(page-4)
        materialize(page)

    def test_projection_cancellation(self):
        self._require_fp64_repair()
        from pla.decode import kda_replayssm_sglang as api

        cases = ((2, False), (8, False), (7, True), (8, True))
        for (t, fold), dtype, start in itertools.product(cases, _STATE_DTYPES, (0, 64)):
            with self.subTest(t=t, fold=fold, dtype=dtype, projection="O" if start == 0 else "D"):
                self._check_projection_cancellation(api, t, fold, start, dtype)

    def _check_projection_cancellation(self, api, t, fold, start, dtype):
        _, (x,), _, _ = _case(t, heads=1, batch=1, layers=1, dtype=dtype)
        h = x["recurrent_state"].zero_()
        # Within one lane, and across three lanes of a four-lane group.
        for row, cols in enumerate(((0, 1, 2), (0, 8, 12))):
            for col, value in zip(cols, (2**26, 1, -(2**26))):
                h[1, 0, row, col] = value
        x["conv_state"].zero_()
        x["conv_weight"].zero_()[:, -1] = 1
        x["mixed_qkv"].zero_()[:, start:start+64] = 1
        x["mixed_qkv"][:, 64-start+4] = 1
        x["g"].fill_(-100)
        for name in ("beta", "A_log", "dt_bias"):
            x[name].zero_()
        rows = [7, 31, 63, 95, 127]
        if fold:
            # Cover every V fragment and the last lane of the last warp.
            # Only the folded H contains the unit between opposite terms.
            h[1, 0, rows, 48] = 2**26
            h[1, 0, rows, 63] = -(2**26)
            x["pending_lens"][0] = 1
            x["d_cache"][0, :, 0].zero_()[0, rows] = 1
            x["k_cache"][0, :, 0].zero_()[0, 57] = 1
            x["g_cache"][0, :, 0].zero_()
        expected = h[1:2].cpu().double()
        if fold:
            expected[0, 0, rows, 57] = 1
        ref, _, _, d, _, _ = _reference(
            x, expected, x["conv_state"][:1].cpu().double(), t)
        out = api.kda_step_fold_verify(**x)
        self.assertTrue(torch.equal(h[1:2].cpu().double(), expected))
        if start == 0:
            _close(out, ref)
        else:
            _close(x["d_cache"][:1, :, :t], d)

    def test_triangular_cancellation_per_token(self):
        self._require_fp64_repair()
        from pla.decode import kda_replayssm_sglang as api

        for t, dtype in itertools.product((2, 4, 8), _STATE_DTYPES):
            with self.subTest(steps=t, dtype=dtype):
                b = 6
                _, (x,), _, _ = _case(t, heads=1, batch=b, layers=1, dtype=dtype)
                slots, rec = x["ssm_state_indices"], x["record_indices"]
                h = x["recurrent_state"].fill_(2**26)
                x["conv_state"].zero_()
                x["conv_weight"].zero_()[:, -1] = 1
                x["g"].fill_(-100)
                x["A_log"].zero_()
                x["dt_bias"].zero_()
                beta = x["beta"].fill_(20).view(b, t)
                q, k, v = x["mixed_qkv"].zero_().view(b, t, 256).split((64, 64, 128), -1)
                q.fill_(1)
                k.fill_(1)
                # Row 0: uniform Q=K. Row 1: near cancellation only at the
                # last token, hidden by large earlier outputs in a global norm.
                q[1, -1, 0] = 1.03125
                k[1, :-1].zero_()
                # Row 2: K/K cancellation in D, without Q/K alignment.
                q[2].zero_()[:, 4] = 1
                # Controls: moderate beta, or saturated beta with orthogonal keys.
                beta[3].zero_()
                q[4].zero_()[:, 0] = 1
                k[4].zero_()[:, 1:t+1].fill_diagonal_(1)
                # Row 5: an accepted update must be folded exactly once.
                v[5, :, ::2] = 0.25
                h[slots[5]] = 2**25
                x["pending_lens"][rec[5]] = 1
                x["d_cache"][rec[5], :, 0] = 2**28
                x["k_cache"][rec[5], :, 0] = 0.125
                x["g_cache"][rec[5], :, 0] = 0
                initial = torch.full((b, 1, 128, 64), 2**26, dtype=torch.float64)
                ref, _, _, d, keys, _ = _reference(
                    x, initial, x["conv_state"][rec].cpu().double(), t)
                out = api.kda_step_fold_verify(**x).view_as(ref).cpu().double()
                updates = x["d_cache"][rec, :, :t].cpu().double()
                for j in range(t):
                    with self.subTest(token=j):
                        torch.testing.assert_close(out[:, j], ref[:, j], rtol=0.005, atol=1.e-12)
                        torch.testing.assert_close(updates[:, :, j], d[:, :, j],
                                                   rtol=3.e-5, atol=1.e-10)
                torch.testing.assert_close(x["k_cache"][rec, :, :t].cpu().double(), keys,
                                           rtol=1.e-5, atol=1.e-8)
                self.assertTrue(torch.equal(h[slots].cpu().double(), initial))
                self.assertFalse(x["pending_lens"].count_nonzero())

    def test_mixed_qkv_address_and_record_capacity(self):
        from pla.decode import kda_replayssm_sglang as api

        state, (x,), _, win = _case(4, heads=1, batch=1, layers=1)
        raw = x["mixed_qkv"].new_empty(4*256 + 1)
        misaligned = torch.utils.dlpack.from_dlpack(raw[1:].view(4, 256))
        self.assertEqual(misaligned.storage_offset(), 0)
        self.assertEqual(misaligned.data_ptr() % 4, 2)
        before = win.clone()
        with self.assertRaisesRegex(RuntimeError, "misaligned"):
            api.kda_step_fold_verify(**dict(x, mixed_qkv=misaligned))
        # Test the shared binding directly, bypassing the Python stride check.
        odd = raw.new_empty(4, 257)[:, :256]
        with self.assertRaisesRegex(RuntimeError, "pair-aligned"):
            api._C.kda_step_fold_verify(
                odd, x["g"], x["beta"], x["conv_weight"], x["A_log"], x["dt_bias"].flatten(),
                x["conv_state"], x["recurrent_state"], x["d_cache"], x["k_cache"],
                x["g_cache"], x["pending_lens"], x["intermediate_conv_window"],
                x["ssm_state_indices"], x["record_indices"], x["intermediate_state_indices"],
                x["cu_seqlens"], raw.new_empty(1, 4, 1, 128), x["lower_bound"],
                None, None, None, None)
        for length in (7, 8):
            records = {key: x[key][:, :, :length].contiguous()
                       for key in ("d_cache", "k_cache", "g_cache")}
            if length == 7:
                with self.assertRaisesRegex(RuntimeError, "cache length"):
                    api.kda_step_fold_verify(**{**x, **records})
                self.assertTrue(torch.equal(win, before))
                self.assertFalse(state["pending_lens"].count_nonzero())
            else:
                self.assertTrue(torch.isfinite(api.kda_step_fold_verify(**{**x, **records})).all())

    def test_repaired_prefix_survives_materialize_and_next_verify(self):
        self._require_fp64_repair()
        for dtype in _STATE_DTYPES:
            for t in (2, 4, 8):
                with self.subTest(dtype=dtype, steps=t):
                    self._check_repaired_prefix(dtype, t)

    def _check_repaired_prefix(self, dtype, t):
        from pla.decode import kda_replayssm_sglang as api

        state, (x,), conv, _ = _case(t, heads=1, batch=3, layers=1, dtype=dtype)
        slots, records = x["ssm_state_indices"], x["record_indices"]
        h = x["recurrent_state"].fill_(2**26)
        h[slots[2]] = -(2**26)
        conv.zero_()
        x["conv_weight"].zero_()[:, -1] = 1
        x["g"].fill_(-100)
        x["A_log"].zero_()
        x["dt_bias"].zero_()
        x["beta"].fill_(20).view(3, t)[2].zero_()
        q, k, v = x["mixed_qkv"].zero_().view(3, t, 256).split((64, 64, 128), -1)
        # One saturated update, then two orthogonal updates with no near-parallel pair.
        q[0, 0].fill_(1)
        k[0, 0].fill_(1)
        q[1, 0, 2] = k[1, 0, 0] = 80
        q[1, 1, :2] = k[1, 1, 1] = 80
        # Moderate beta: the last addition, not the dot, loses the residual.
        q[2, 0].fill_(128)
        k[2, 0].fill_(128)
        v[2, 0].fill_(2**29)
        ref, hs, *_ = _reference(x, h[slots].cpu().double(), x["conv_state"][records].cpu().double(), t)
        ids = torch.empty_like(records)
        out = api.kda_step_fold_verify(**x, commit_indices=ids).view_as(ref).cpu().double()
        for j in range(t):
            torch.testing.assert_close(out[:, j], ref[:, j], rtol=.005, atol=1.e-12)
        counts = records.new_tensor([1, 2, 1])
        api.kda_step_fold_commit(pending_lens=state["pending_lens"], commit_indices=ids,
                                 accept_lens=counts, spec_len=t)
        saved = {name: tensor.clone() for name, tensor in state.items()}
        api.kda_step_fold_materialize(**saved, state_batch_indices=slots, commit_indices=ids)
        expected = hs[torch.arange(3), counts.cpu()-1]
        got = saved["recurrent_state"][0, slots].cpu().double()
        torch.testing.assert_close(got, expected, rtol=.002, atol=1.e-12)
        # Reuse the pools with a normal window. The old repair must be consumed
        # once, even when the new records overwrite the previous coefficients.
        x["mixed_qkv"].zero_()
        x["beta"].zero_()
        api.kda_step_fold_verify(**x)
        self.assertTrue(torch.equal(state["recurrent_state"], saved["recurrent_state"]))
        self.assertFalse(state["pending_lens"].count_nonzero())
        self.assertFalse(x["g_cache"][records, :, x["g_cache"].size(2)//2, 0].count_nonzero())

    def test_rollback_rejects_physical_aliases_before_writes(self):
        from pla.decode import kda_replayssm_sglang as api

        # Independent storage wrappers must still be compared by byte address.
        def alias(t, shape):
            view = t.view(torch.int32).flatten()[:2].view(shape)
            return torch.utils.dlpack.from_dlpack(view)

        for dst, src in itertools.product(("conv_state", "pending_lens"), (
                "commit_indices", "accept_lens", "last_correct_step_indices",
                "intermediate_state_indices", "intermediate_conv_window")):
            with self.subTest(dst=dst, src=src):
                conv = torch.zeros(1, 2, 3, 256, device="cuda", dtype=torch.bfloat16)
                window = conv.new_ones((1, 2, 4, 3, 256))
                ids = torch.arange(2, device="cuda", dtype=torch.int32)
                args = dict(conv_state=conv, intermediate_conv_window=window,
                            pending_lens=ids.new_zeros((1, 2, 1)), commit_indices=ids,
                            accept_lens=ids + 1, last_correct_step_indices=ids.clone(),
                            intermediate_state_indices=ids.clone(), spec_len=4)
                if src == "intermediate_conv_window":
                    args[dst] = (torch.utils.dlpack.from_dlpack(window[:, :, 0])
                                 if dst == "conv_state" else alias(window, (1, 2, 1)))
                else:
                    args[src] = alias(args[dst], (2,)).copy_(args[src])
                before = [args[k].clone() for k in ("conv_state", "pending_lens")]
                with self.assertRaisesRegex(RuntimeError, "overlap"):
                    api.kda_step_fold_commit(**args)
                for key, copy in zip(("conv_state", "pending_lens"), before):
                    self.assertTrue(torch.equal(args[key].view(torch.int32), copy.view(torch.int32)))

        args.update(conv_state=conv, pending_lens=alias(conv, (1, 2, 1)))
        with self.assertRaisesRegex(RuntimeError, "overlap"):
            api.kda_step_fold_commit(**args)

    def test_materialize_one_record_to_multiple_checkpoints(self):
        from pla.decode import kda_replayssm_sglang as api

        for dtype in _STATE_DTYPES:
            state, _, _, _ = _case(4, heads=2, layers=2, dtype=dtype)
            h, pending = state["recurrent_state"], state["pending_lens"]
            h.zero_()
            h[:, 1] = 1
            state["g_cache"].zero_()
            state["d_cache"].fill_(2.)
            state["k_cache"].fill_(.5)
            # Mix repaired and ordinary records, multiple layers, duplicate
            # pairs, a masked destination and an unrelated pending request.
            state["g_cache"][:, 0, 1, 8, 0] = 1.
            state["d_cache"][:, 0, 1, 8:] = 0.
            state["k_cache"][:, 0, 1, 8:] = 0.
            slots = pending.new_tensor([0, 1, 1, -1, 2, 3, 3, -1])
            records = pending.new_tensor([0, 0, 0, 1, 0, 0, 0, -1])
            pending[:, 0] = 2
            pending[:, 1] = 1

            def export():
                api.kda_step_fold_materialize(**state, state_batch_indices=slots,
                                             export_record_indices=records)

            export()
            self.assertTrue((h[:, [0, 2, 3]] == 2).all())
            self.assertTrue((h[:, 1] == 3).all())
            self.assertFalse(pending[:, 0].count_nonzero())
            self.assertTrue((pending[:, 1] == 1).all())
            export()
            self.assertTrue((h[:, [0, 2, 3]] == 2).all())
            self.assertTrue((h[:, 1] == 3).all())
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                export()
            slots[1:3] = 4
            pending[:, 0] = 1
            graph.replay()
            self.assertTrue((h[:, [0, 2, 3]] == 3).all())
            self.assertTrue((h[:, 1] == 3).all())
            self.assertTrue((h[:, 4] == 1).all())
            self.assertFalse(pending[:, 0].count_nonzero())
            self.assertTrue((pending[:, 1] == 1).all())

    def test_state_and_projection_residuals(self):
        self._require_fp64_repair()
        for dtype, t in itertools.product(_STATE_DTYPES, range(2, 9)):
            with self.subTest(dtype=dtype, steps=t):
                self._check_state_and_projection_residuals(dtype, t)

    def _check_state_and_projection_residuals(self, dtype, t):
        from pla.decode import kda_replayssm_sglang as api

        state, (x,), conv, _ = _case(t, heads=1, batch=4, layers=1, dtype=dtype)
        slots, rec = x["ssm_state_indices"], x["record_indices"]
        h = x["recurrent_state"].zero_()
        conv.zero_()
        x["conv_weight"].zero_()[:, -1] = 1
        x["lower_bound"] = -120.
        x["g"].fill_(-100).view(4, t, 64)[1].zero_()
        x["A_log"].zero_()
        x["dt_bias"].zero_()
        x["beta"].zero_().view(4, t)[0, 0] = 20
        q, k, v = x["mixed_qkv"].zero_().view(4, t, 256).split((64, 64, 128), -1)
        # No query observes this key. Only the accepted H reveals the error.
        h[slots[0]] = 2**26
        k[0, 0].fill_(80)
        # exp(-120) underflows as a float, but H * exp(-120) is representable.
        h[slots[1]] = 1.e38
        q[1, :2].fill_(80)
        # A well-conditioned dot followed by cancellation in D = U - Hk.
        h[slots[2], 0, :, 0] = 2**26
        h[slots[2], 0, :, 1] = 1
        k[2, 0, :4] = 256
        v[2, 0].fill_(2**25)
        q[2, 0, 6] = 80
        # Large terms cancel across MMA fragments, exposing a unit term.
        h[slots[3], 0, :, 0] = 2**26
        h[slots[3], 0, :, 4] = 1
        h[slots[3], 0, :, 32] = -(2**26)
        q[3, 0].fill_(80)
        k[3, 0, 35] = 80
        ref, hs, _, ds, *_ = _reference(
            x, h[slots].cpu().double(), x["conv_state"][rec].cpu().double(), t)
        ids = torch.empty_like(rec)
        out = api.kda_step_fold_verify(**x, commit_indices=ids).view_as(ref)
        torch.testing.assert_close(out.cpu().double(), ref, rtol=.005, atol=0.)
        torch.testing.assert_close(x["d_cache"][rec[2], 0, 0].cpu().double(),
                                   ds[2, 0, 0], rtol=1.e-5, atol=0.)
        counts = rec.new_tensor([1, 2, 1, 1])
        api.kda_step_fold_commit(pending_lens=state["pending_lens"], commit_indices=ids,
                                 accept_lens=counts, spec_len=t)
        saved = {name: tensor.clone() for name, tensor in state.items()}
        api.kda_step_fold_materialize(**saved, state_batch_indices=slots, commit_indices=ids)
        expected = hs[torch.arange(4), counts.cpu()-1]
        torch.testing.assert_close(saved["recurrent_state"][0, slots].cpu().double(),
                                   expected, rtol=.005, atol=0.)
        x["mixed_qkv"].zero_()
        x["beta"].zero_()
        api.kda_step_fold_verify(**x)
        self.assertTrue(torch.equal(state["recurrent_state"], saved["recurrent_state"]))
        self.assertFalse(state["pending_lens"].count_nonzero())

    @staticmethod
    def _undamped_window(dtype, t, batch, norm=False):
        state, (x,), conv, _ = _case(t, heads=1, batch=batch, layers=1, dtype=dtype, norm=norm)
        conv.zero_()
        x["conv_weight"].zero_()[:, -1] = 1
        x["g"].fill_(-100)
        for name in ("A_log", "dt_bias", "beta", "recurrent_state", "mixed_qkv"):
            x[name].zero_()
        return state, x, x["mixed_qkv"].view(batch, t, 256).split((64, 64, 128), -1)

    def test_finite_inputs_overflow_reductions(self):
        self._require_fp64_repair()
        from pla.decode import kda_replayssm_sglang as api

        for dtype, t in itertools.product(_STATE_DTYPES, (2, 4, 8)):
            with self.subTest(dtype=dtype, steps=t):
                _, x, (q, k, v) = self._undamped_window(dtype, t, 4)
                slots, rec = x["ssm_state_indices"], x["record_indices"]
                x["recurrent_state"][slots[:2]] = 1.
                # A single square overflows in row 0. Only the reduction
                # overflows in row 1. The last two rows exercise K and KQ.
                q[0].fill_(2.**64)
                q[1].fill_(2.**62)
                q[2].fill_(1.)
                q[3].fill_(2.**64)
                k[2:].fill_(2.**64)
                v[2:].fill_(4.)
                ref, _, _, d, key, _ = _reference(
                    x, x["recurrent_state"][slots].cpu().double(),
                    x["conv_state"][rec].cpu().double(), t)
                out = api.kda_step_fold_verify(**x).view_as(ref)
                torch.testing.assert_close(out.cpu().double(), ref, rtol=.005, atol=0.)
                for name, expected in (("d_cache", d), ("k_cache", key)):
                    torch.testing.assert_close(x[name][rec, :, :t].cpu().double(),
                                               expected, rtol=1.e-5, atol=0.)

    def test_rms_overflow_retains_normalized_values(self):
        self._require_fp64_repair()
        from pla.decode import kda_replayssm_sglang as api

        for dtype in _STATE_DTYPES:
            _, x, (q, _, _) = self._undamped_window(dtype, 8, 4, norm=True)
            slots, rec = x["ssm_state_indices"], x["record_indices"]
            q.fill_(1.)
            x["onorm_gate"].zero_()
            x["onorm_weight"].fill_(1.)
            # Finite squares with an overflowing sum, an overflowing
            # square, and an inverse RMS below the normal FP32 range.
            for i, exponent in enumerate((61, 64, 127, 0)):
                x["recurrent_state"][slots[i]] = 2.**exponent
            x["recurrent_state"][:, :, ::2].neg_()
            ref, *_ = _reference(x, x["recurrent_state"][slots].cpu().double(),
                                 x["conv_state"][rec].cpu().double(), 8)
            out = api.kda_step_fold_verify(**x).view_as(ref)
            torch.testing.assert_close(out.cpu().double(), ref, rtol=.005, atol=0.)

    def test_accepted_update_without_query(self):
        self._require_fp64_repair()
        from pla.decode import kda_replayssm_sglang as api

        for dtype, t in itertools.product(_STATE_DTYPES, range(2, 9)):
            with self.subTest(dtype=dtype, steps=t):
                state, x, (q, k, v) = self._undamped_window(dtype, t, 5)
                slots, rec = x["ssm_state_indices"], x["record_indices"]
                # All queries are zero. Only the next window sees the residual.
                x["recurrent_state"][slots, 0, :, 0] = -(2.**26) + 192
                for i, pos in enumerate((0, t-1, t-1)):
                    k[i, pos, 0] = 1.
                    v[i, pos].fill_(2.**26)
                # Only the first H coordinate cancels for a multi-axis K.
                x["recurrent_state"][slots[3], 0, :, 0] = -(2.**26)
                k[3, 0, :4] = 1.
                v[3, 0].fill_(3.5 * 2.**26)
                # The same conditioning issue can occur at moderate scale.
                x["recurrent_state"][slots[4], 0, :, 0] = -32.
                k[4, 0, 0] = 1.
                v[4, 0].fill_(32.)
                ids = torch.empty_like(rec)
                _, hs, *_ = _reference(x, x["recurrent_state"][slots].cpu().double(),
                                       x["conv_state"][rec].cpu().double(), t)
                self.assertFalse(api.kda_step_fold_verify(**x, commit_indices=ids).count_nonzero())
                # Accept the first/last update or reject the last one.
                counts = rec.new_tensor([1, t, t-1, 1, 1])
                api.kda_step_fold_commit(pending_lens=state["pending_lens"], commit_indices=ids,
                                         accept_lens=counts, spec_len=t)
                exported = {name: tensor.clone() for name, tensor in state.items()}
                api.kda_step_fold_materialize(**exported, state_batch_indices=slots,
                                             commit_indices=ids)
                expected = hs[torch.arange(len(counts)), counts.cpu()-1]
                torch.testing.assert_close(exported["recurrent_state"][0, slots].cpu().double(),
                                           expected, rtol=1.e-4, atol=0.)
                k.zero_()
                v.zero_()
                q[:, :, 0] = 1.
                ref, *_ = _reference(x, expected, x["conv_state"][rec].cpu().double(), t)
                observed = api.kda_step_fold_verify(**x).view_as(ref)
                torch.testing.assert_close(observed.cpu().double(), ref, rtol=.005, atol=0.)
                self.assertTrue(torch.equal(state["recurrent_state"], exported["recurrent_state"]))

    def test_replay_range_and_coordinate_residual(self):
        self._require_fp64_repair()
        from pla.decode import kda_replayssm_sglang as api

        for dtype, t in itertools.product(_STATE_DTYPES, range(2, 9)):
            with self.subTest(dtype=dtype, steps=t):
                state, x, (q, k, v) = self._undamped_window(dtype, t, 8, norm=True)
                slots, rec = x["ssm_state_indices"], x["record_indices"]
                h = x["recurrent_state"]
                x["onorm_gate"].zero_()
                x["onorm_weight"].fill_(1.)
                # Both signs of D exceed FP32, while H and D*K stay finite.
                # Odd V rows of the first head use ordinary D in the same record.
                h[slots[0]] = 2.**127
                h[slots[0], 0, 1::2] = 1.
                h[slots[1]] = -(2.**127)
                k[:2, 0].fill_(80.)
                # One coordinate cancels while the net projection stays large.
                # Mix different scales, coordinates and acceptance boundaries.
                for i, pos, col, mag in ((2, 0, 0, 32.), (3, t-1, 60, 16.), (4, t-1, 12, 32.)):
                    h[slots[i], 0, :, col] = -mag
                    k[i, pos, col:col+4] = 80.
                    v[i, pos].fill_(3.5 * mag)
                # A routine update in the same launch must not inherit a scale.
                h[slots[5]] = 1.
                k[5, 0].fill_(80.)
                v[5, 0].fill_(2.)
                # Half decay with a disjoint query and with a dense query.
                # Round lower_bound to the actual FP32 argument for the oracle.
                x["lower_bound"] = -2 * torch.tensor(2., dtype=torch.float32).log().item()
                x["g"].view(8, t, 64)[6:, 0].zero_()
                h[slots[6:], 0, :, 8] = -64.
                q[6, 0, 33] = 2.
                q[7, 0].fill_(2.)
                k[6:, 0, 8:12] = 80.
                v[6:, 0].fill_(112.)
                history = x["conv_state"][rec].cpu().double()
                first, hs, _, ds, *_ = _reference(x, h[slots].cpu().double(), history, t)
                self.assertTrue((ds[:2, 0, 0, ::2].abs() > torch.finfo(torch.float32).max).all())
                self.assertTrue((ds[0, 0, 0, 1::2].abs() < 8).all())
                ids = torch.empty_like(rec)
                out = api.kda_step_fold_verify(**x, commit_indices=ids).view_as(first)
                self.assertTrue(torch.equal(out.cpu(), first.to(out.dtype)))
                for start in (0, x["d_cache"].size(2) // 2):
                    self.assertTrue(torch.isfinite(x["d_cache"][rec[:2], :, start:start+t]).all())
                counts = rec.new_tensor([1, t, 1, t, t-1, 1, 1, 1])
                api.kda_step_fold_commit(pending_lens=state["pending_lens"], commit_indices=ids,
                                         accept_lens=counts, spec_len=t)
                saved = {name: buf.clone() for name, buf in state.items()}
                api.kda_step_fold_materialize(**saved, state_batch_indices=slots, commit_indices=ids)
                expected = hs[torch.arange(len(counts)), counts.cpu()-1]
                torch.testing.assert_close(saved["recurrent_state"][0, slots].cpu().double(),
                                           expected, rtol=1.e-4, atol=0.)
                # The next query sees the tiny residual through RMS normalization.
                x["onorm_eps"] = 1.e-20
                q.zero_()
                k.zero_()
                v.zero_()
                for i, col in enumerate((0, 0, 0, 60, 12, 0, 8, 8)):
                    q[i, :, col] = 80.
                ref, *_ = _reference(x, expected, history, t)
                self.assertGreater(ref[2, 0, 0, 0].abs().item(), 0.3)
                self.assertGreater(ref[7, 0, 0, 0].abs().item(), 0.49)
                out = api.kda_step_fold_verify(**x).view_as(ref)
                # Mixed-scale rows can normalize into the BF16 subnormal range.
                # Compare the stored bits with the rounded dense oracle.
                self.assertTrue(torch.equal(out.cpu(), ref.to(out.dtype)))
                self.assertTrue(torch.equal(state["recurrent_state"], saved["recurrent_state"]))

    def test_fp32_low_bits_and_pitched_slots(self):
        from pla.decode import kda_replayssm_sglang as api

        state, (x,), _, _ = _case(2, heads=1, batch=1, layers=1, dtype=torch.float32)
        # The extra four floats give a 16-byte-aligned pitch, not a multiple
        # of eight elements. H has more slots than the D/K/g record pool.
        raw = torch.zeros(1, 6, 128*64+4, device="cuda")
        raw[..., -4:] = 42
        h = raw[..., :-4].view(1, 6, 1, 128, 64)
        x["recurrent_state"], state["recurrent_state"] = h[0], h
        x["ssm_state_indices"].fill_(5)
        x["record_indices"].zero_()
        h[0, 5, :, :, 0] = 1
        h[0, 5, :, :, 1] = -1
        # A tiny accepted update makes the first column 1+2^-16. Rounding
        # it to BF16 or TF32 before projecting onto equal Q would yield zero.
        x["pending_lens"][0] = 1
        x["d_cache"][0, :, 0].fill_(2.0**-16)
        x["k_cache"][0, :, 0].zero_()
        x["k_cache"][0, :, 0, 0] = 1
        x["g_cache"][0, :, 0].zero_()
        x["conv_state"].zero_()
        x["conv_weight"].zero_()
        x["conv_weight"][:, -1] = 1
        x["mixed_qkv"].zero_()
        x["mixed_qkv"][:, :2] = 1
        x["g"].fill_(-100)
        x["A_log"].zero_()
        x["dt_bias"].zero_()
        saved = {name: v.clone() for name, v in state.items() if name != "recurrent_state"}
        saved["recurrent_state"] = raw.clone()[..., :-4].view_as(h)
        api.kda_step_fold_materialize(
            **saved, state_batch_indices=x["ssm_state_indices"],
            export_record_indices=x["record_indices"])
        out = api.kda_step_fold_verify(**x)
        self.assertTrue(torch.equal(h, saved["recurrent_state"]))
        self.assertTrue((h[0, 5, :, :, 0] == 1 + 2.0**-16).all())
        self.assertTrue((raw[..., -4:] == 42).all())
        self.assertFalse(h[0, :5].count_nonzero())
        expected = (2.0**-16) * (64**-0.5) * (2**-0.5)
        torch.testing.assert_close(out.float(), torch.full_like(out.float(), expected),
                                   rtol=0.01, atol=0)

    def test_invalid_inputs_leave_state_unchanged(self):
        from pla.decode import kda_replayssm_sglang as api

        state, (x,), conv, win = _case(4, layers=1)
        before = conv.clone()
        slots = x["ssm_state_indices"]
        unaligned = torch.empty(16, 769, dtype=torch.bfloat16, device="cuda")[:, :768]
        with self.assertRaises(ValueError):
            api.kda_step_fold_verify(**{**x, "mixed_qkv": unaligned})
        with self.assertRaises(ValueError):
            api.kda_step_fold_commit(
                pending_lens=state["pending_lens"], commit_indices=torch.zeros_like(x["record_indices"]),
                accept_lens=slots.float(), spec_len=4, conv_state=conv,
                intermediate_conv_window=win, last_correct_step_indices=torch.zeros_like(slots),
                intermediate_state_indices=x["intermediate_state_indices"],
            )
        self.assertTrue(torch.equal(before, conv))
        self.assertFalse(state["pending_lens"].count_nonzero())

    def test_split_qkv_matches_unified(self):
        from pla.decode import kda_replayssm_sglang as api

        t, heads, batch = 5, 4, 4
        rows = batch * t
        qk_w = heads * 128
        for dtype in _STATE_DTYPES:
            for form in ("tuple", "kwarg"):
                with self.subTest(dtype=dtype, form=form):
                    state_u, (x_u,), conv_u, win_u = _case(
                        t, sliding=False, norm=True, heads=heads, batch=batch, layers=1, dtype=dtype
                    )
                    state_s = {k: v.clone() for k, v in state_u.items()}
                    conv_s, win_s = conv_u.clone(), win_u.clone()
                    x_s = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in x_u.items()}
                    for k in state_s:
                        x_s[k] = state_s[k][0]
                    x_s["conv_state"] = conv_s[0]
                    x_s["intermediate_conv_window"] = win_s[0]

                    # Build independently strided, non-contiguous Q|K and V views
                    # with distinct pair-aligned storage offsets and row strides.
                    qk_buf = torch.randn(rows, qk_w + 16, device="cuda", dtype=torch.bfloat16)
                    v_buf = torch.randn(rows, qk_w + 24, device="cuda", dtype=torch.bfloat16)
                    qk_view = qk_buf[:, 4 : 4 + qk_w]
                    v_view = v_buf[:, 6 : 6 + qk_w]
                    unified = torch.cat((qk_view, v_view), dim=-1)
                    x_u["mixed_qkv"] = unified
                    if form == "tuple":
                        x_s["mixed_qkv"] = (qk_view, v_view)
                    else:
                        x_s["mixed_qkv"] = qk_view
                        x_s["mixed_v"] = v_view

                    cidx_u = torch.empty(batch, device="cuda", dtype=torch.int32)
                    cidx_s = torch.empty(batch, device="cuda", dtype=torch.int32)
                    for step in range(2):
                        out_u = api.kda_step_fold_verify(**x_u, commit_indices=cidx_u)
                        out_s = api.kda_step_fold_verify(**x_s, commit_indices=cidx_s)
                        self.assertTrue(torch.equal(out_u, out_s))
                        self.assertTrue(torch.equal(win_u, win_s))
                        self.assertTrue(torch.equal(cidx_u, cidx_s))
                        rec = x_u["record_indices"]
                        for key in ("d_cache", "k_cache", "g_cache"):
                            self.assertTrue(torch.equal(state_u[key][0, rec, :, :t], state_s[key][0, rec, :, :t]))
                            self.assertTrue(
                                torch.equal(state_u[key].view(torch.int32), state_s[key].view(torch.int32))
                            )
                        self.assertTrue(torch.equal(state_u["recurrent_state"], state_s["recurrent_state"]))
                        if step == 0:
                            acc = torch.tensor([1, 2, t - 1, t], device="cuda", dtype=torch.int32)
                            api.kda_step_fold_commit(
                                pending_lens=state_u["pending_lens"], commit_indices=cidx_u,
                                accept_lens=acc, spec_len=t, conv_state=conv_u,
                                intermediate_conv_window=win_u, last_correct_step_indices=acc - 1,
                                intermediate_state_indices=x_u["intermediate_state_indices"],
                            )
                            api.kda_step_fold_commit(
                                pending_lens=state_s["pending_lens"], commit_indices=cidx_s,
                                accept_lens=acc, spec_len=t, conv_state=conv_s,
                                intermediate_conv_window=win_s, last_correct_step_indices=acc - 1,
                                intermediate_state_indices=x_s["intermediate_state_indices"],
                            )

    def test_split_qkv_validation_errors(self):
        from pla.decode import kda_replayssm_sglang as api

        state, (x,), conv, win = _case(4, heads=3, batch=4, layers=1)
        rows, h = x["mixed_qkv"].shape[0], 3
        qk_w = h * 128
        qk = x["mixed_qkv"][:, :qk_w]
        v = x["mixed_qkv"][:, qk_w:]
        before_conv, before_h = conv.clone(), state["recurrent_state"].clone()

        # Bad tuple lengths and combining tuple mixed_qkv with mixed_v.
        with self.assertRaises(ValueError):
            api.kda_step_fold_verify(**{**x, "mixed_qkv": (qk,)})
        with self.assertRaises(ValueError):
            api.kda_step_fold_verify(**{**x, "mixed_qkv": (qk, v, v)})
        with self.assertRaises(ValueError):
            api.kda_step_fold_verify(**{**x, "mixed_qkv": (qk, v), "mixed_v": v})
        # Row-count mismatch.
        with self.assertRaises(ValueError):
            api.kda_step_fold_verify(**{**x, "mixed_qkv": qk, "mixed_v": v[:-1]})
        # Odd storage offset and odd row stride on mixed_v.
        v_odd_off = torch.empty(rows, qk_w + 4, dtype=torch.bfloat16, device="cuda")[:, 1 : 1 + qk_w]
        with self.assertRaises(ValueError):
            api.kda_step_fold_verify(**{**x, "mixed_qkv": qk, "mixed_v": v_odd_off})
        v_odd_stride = torch.empty(rows, qk_w + 1, dtype=torch.bfloat16, device="cuda")[:, :qk_w]
        with self.assertRaises(ValueError):
            api.kda_step_fold_verify(**{**x, "mixed_qkv": qk, "mixed_v": v_odd_stride})
        # Wrong column width on mixed_v.
        with self.assertRaises(RuntimeError):
            api.kda_step_fold_verify(**{**x, "mixed_qkv": qk, "mixed_v": v[:, : h * 64]})
        # Physical aliasing between mixed_v and out must be rejected before writes.
        out_alias = torch.empty(1, rows, h, 128, dtype=torch.bfloat16, device="cuda")
        with self.assertRaises(RuntimeError):
            api.kda_step_fold_verify(
                **{**x, "mixed_qkv": qk, "mixed_v": out_alias.view(rows, qk_w), "out": out_alias}
            )
        self.assertTrue(torch.equal(before_conv, conv))
        self.assertTrue(torch.equal(before_h, state["recurrent_state"]))

    def test_split_qkv_fp64_repair(self):
        self._require_fp64_repair()
        from pla.decode import kda_replayssm_sglang as api

        t, batch = 4, 4
        for dtype in _STATE_DTYPES:
            with self.subTest(dtype=dtype):
                state_u, x_u, (q, k, v) = self._undamped_window(dtype, t, batch)
                slots, rec = x_u["ssm_state_indices"], x_u["record_indices"]
                x_u["recurrent_state"][slots, 0, :, 0] = -(2.0**26) + 192
                k[:, 0, 0] = 1.0
                v[:, 0].fill_(2.0**26)
                q[:, 0, 0] = 1.0

                rows, qk_w = x_u["mixed_qkv"].shape[0], 128
                qk_buf = torch.zeros(rows, qk_w + 8, dtype=torch.bfloat16, device="cuda")
                v_buf = torch.zeros(rows, qk_w + 12, dtype=torch.bfloat16, device="cuda")
                qk_buf[:, 2 : 2 + qk_w].copy_(x_u["mixed_qkv"][:, :qk_w])
                v_buf[:, 4 : 4 + qk_w].copy_(x_u["mixed_qkv"][:, qk_w:])
                qk_view = qk_buf[:, 2 : 2 + qk_w]
                v_view = v_buf[:, 4 : 4 + qk_w]

                state_s = {name: buf.clone() for name, buf in state_u.items()}
                x_s = {name: (val.clone() if isinstance(val, torch.Tensor) else val) for name, val in x_u.items()}
                for name in state_s:
                    x_s[name] = state_s[name][0]
                x_s["mixed_qkv"] = (qk_view, v_view)

                out_u = api.kda_step_fold_verify(**x_u)
                out_s = api.kda_step_fold_verify(**x_s)
                self.assertTrue(torch.equal(out_u, out_s))
                for name in ("d_cache", "k_cache", "g_cache"):
                    self.assertTrue(torch.equal(state_u[name][0, rec, :, :t], state_s[name][0, rec, :, :t]))
                    self.assertTrue(
                        torch.equal(state_u[name].view(torch.int32), state_s[name].view(torch.int32))
                    )
                self.assertTrue(torch.equal(state_u["recurrent_state"], state_s["recurrent_state"]))

    def _assert_materialize_matches_ref(
        self, h, d, k, g, pending, dst_list, rec_list, dtype, run_fn
    ):
        layers, slots_total, heads = h.shape[0], h.shape[1], h.shape[2]
        rec_total = d.shape[1]
        # Last valid owner wins for duplicate destination slots.
        owner = {}
        for i, (s_id, r_id) in enumerate(zip(dst_list, rec_list)):
            if 0 <= s_id < slots_total and 0 <= r_id < rec_total:
                owner[s_id] = (i, r_id)
        unowned = [s_id for s_id in range(slots_total) if s_id not in owner]

        # Keep pre-call state in native dtype on device and verify one layer
        # and one slot at a time in float64 on CPU to keep host RAM bounded.
        h_before = h.clone()
        p_before = pending.cpu()
        p_expected = p_before.clone()
        for _, r_id in owner.values():
            p_expected[:, r_id, :] = 0

        run_fn()

        tol = 1e-4 if dtype == torch.float32 else 5e-3
        self.assertTrue(torch.equal(pending.cpu(), p_expected))
        for l_idx in range(layers):
            h_before_l = h_before[l_idx].cpu()
            h_after_l = h[l_idx].cpu()
            if unowned:
                self.assertTrue(torch.equal(h_after_l[unowned], h_before_l[unowned]))
            for s_id, (_, r_id) in owner.items():
                counts = p_before[l_idx, r_id]
                max_a = int(counts.max().item())
                if max_a <= 0:
                    self.assertTrue(torch.equal(h_after_l[s_id], h_before_l[s_id]))
                    continue
                st = h_before_l[s_id].double()
                d_r = d[l_idx, r_id].cpu().double()
                k_r = k[l_idx, r_id].cpu().double()
                g_r = g[l_idx, r_id].cpu().double()
                for step in range(max_a):
                    active_h = counts > step
                    if active_h.any():
                        st[active_h] = (
                            st[active_h] * g_r[active_h, step].exp().unsqueeze(1)
                            + d_r[active_h, step].unsqueeze(2) * k_r[active_h, step].unsqueeze(1)
                        )
                has_upd = counts > 0
                if has_upd.any():
                    st[has_upd] = st[has_upd].to(dtype).double()
                torch.testing.assert_close(h_after_l[s_id].double(), st, rtol=tol, atol=tol)
                del st, d_r, k_r, g_r
            del h_before_l, h_after_l
        del h_before, p_before, p_expected

    def test_materialize_compacted_multi_row_and_replay(self):
        from pla.decode import kda_replayssm_sglang as api

        # Exercise heads * layers >= 256 AND active owners > compact_row_blocks
        # (heads=16, layers=20 -> hl=320, row_blocks=38, active=48;
        #  heads=64, layers=16 -> hl=1024, row_blocks=12, active=40)
        # so blocks process multiple rows per block, mixing pending=0 and >0,
        # duplicate destinations, masked (-1) entries, and active -> empty -> active replay.
        configs = (
            (16, 20, 48, torch.float32),
            (64, 16, 40, torch.bfloat16),
        )
        for heads, layers, active_n, dtype in configs:
            with self.subTest(heads=heads, layers=layers, active_n=active_n, dtype=dtype):
                torch.manual_seed(9100 + heads + layers)
                slots_total = active_n + 12
                rec_total = active_n + 10
                rec_len = 16
                h = torch.randn(layers, slots_total, heads, 128, 64, device="cuda", dtype=dtype) * 0.1
                d = torch.randn(layers, rec_total, heads, rec_len, 128, device="cuda", dtype=torch.float32) * 0.05
                k = torch.randn(layers, rec_total, heads, rec_len, 64, device="cuda", dtype=torch.float32) * 0.1
                g = -torch.rand(layers, rec_total, heads, rec_len, 64, device="cuda", dtype=torch.float32) * 0.2
                pending = torch.zeros(layers, rec_total, heads, device="cuda", dtype=torch.int32)

                # Fill mix of zero and nonzero pending counts (1..4) for first active_n records.
                for r in range(active_n):
                    count = 0 if (r % 5 == 0) else (r % 4) + 1
                    pending[:, r, :] = count
                # Mix in a repaired record when native FP64 repair is compiled in.
                repaired_rec = 3
                if api._C._kda_step_fold_fp64_repair:
                    pending[:, repaired_rec, 0] = 2
                    d[:, repaired_rec, 0, rec_len // 2 : rec_len // 2 + 2].zero_()
                    k[:, repaired_rec, 0, rec_len // 2 : rec_len // 2 + 2].zero_()
                    g[:, repaired_rec, 0, rec_len // 2, 0] = 1.0

                state = dict(recurrent_state=h, d_cache=d, k_cache=k, g_cache=g, pending_lens=pending)

                # Phase 1 (active, with duplicate destination, pending-record fan-out
                # to distinct checkpoints, and masked rows).
                dst_1 = list(range(active_n)) + [0, active_n + 8, active_n + 9, -1, -1]
                rec_1 = list(range(active_n)) + [0, 1, repaired_rec, -1, 1]
                dst_1_t = torch.tensor(dst_1, device="cuda", dtype=torch.int32)
                rec_1_t = torch.tensor(rec_1, device="cuda", dtype=torch.int32)
                self._assert_materialize_matches_ref(
                    h, d, k, g, pending, dst_1, rec_1, dtype,
                    lambda: api.kda_step_fold_materialize(
                        **state, state_batch_indices=dst_1_t, export_record_indices=rec_1_t
                    ),
                )
                del dst_1_t, rec_1_t

                # Phase 2 (fully masked after refilling pending -> state and pending must stay bit-exact).
                for r in range(active_n):
                    pending[:, r, :] = 1 if (r % 2 == 0) else 2
                if api._C._kda_step_fold_fp64_repair:
                    pending[:, repaired_rec, 0] = 2
                h_snap, p_snap = h.clone(), pending.clone()
                masked = torch.full((active_n + 8,), -1, device="cuda", dtype=torch.int32)
                api.kda_step_fold_materialize(
                    **state, state_batch_indices=masked, export_record_indices=masked,
                )
                self.assertTrue(torch.equal(h, h_snap))
                self.assertTrue(torch.equal(pending, p_snap))
                del h_snap, p_snap, masked

                # Phase 3 (active again on shifted slots with fan-out -> verifies compact
                # list & counter rebuild).
                dst_3 = list(range(active_n, active_n + 8)) + list(range(0, active_n - 8)) + [
                    active_n + 10, active_n + 11,
                ]
                rec_3 = list(range(active_n)) + [1, repaired_rec]
                dst_3_t = torch.tensor(dst_3, device="cuda", dtype=torch.int32)
                rec_3_t = torch.tensor(rec_3, device="cuda", dtype=torch.int32)
                self._assert_materialize_matches_ref(
                    h, d, k, g, pending, dst_3, rec_3, dtype,
                    lambda: api.kda_step_fold_materialize(
                        **state, state_batch_indices=dst_3_t, export_record_indices=rec_3_t
                    ),
                )
                del dst_3_t, rec_3_t, state, h, d, k, g, pending

    def test_materialize_compacted_cuda_graph_replay(self):
        from pla.decode import kda_replayssm_sglang as api

        # Capture once on the compacted multi-row path (hl=320 >= 256, n=53 ->
        # hl*n=16960 > 8192, row_blocks=38 < 50 active owners) with fixed-size
        # index buffers and replay active -> fully masked -> active transitions,
        # including fan-out of nonzero-pending records to distinct checkpoints.
        heads, layers, active_n = 16, 20, 48
        slots_total = active_n + 12
        rec_total = active_n + 10
        rec_len = 16
        n = active_n + 5
        for dtype in _STATE_DTYPES:
            with self.subTest(dtype=dtype):
                torch.manual_seed(9300 + (0 if dtype == torch.float32 else 1))
                h = torch.randn(layers, slots_total, heads, 128, 64, device="cuda", dtype=dtype) * 0.1
                d = torch.randn(layers, rec_total, heads, rec_len, 128, device="cuda", dtype=torch.float32) * 0.05
                k = torch.randn(layers, rec_total, heads, rec_len, 64, device="cuda", dtype=torch.float32) * 0.1
                g = -torch.rand(layers, rec_total, heads, rec_len, 64, device="cuda", dtype=torch.float32) * 0.2
                pending = torch.zeros(layers, rec_total, heads, device="cuda", dtype=torch.int32)
                dst_buf = torch.full((n,), -1, device="cuda", dtype=torch.int32)
                rec_buf = torch.full((n,), -1, device="cuda", dtype=torch.int32)

                repaired_rec = 3
                if api._C._kda_step_fold_fp64_repair:
                    d[:, repaired_rec, 0, rec_len // 2 : rec_len // 2 + 2].zero_()
                    k[:, repaired_rec, 0, rec_len // 2 : rec_len // 2 + 2].zero_()
                    g[:, repaired_rec, 0, rec_len // 2, 0] = 1.0

                state = dict(recurrent_state=h, d_cache=d, k_cache=k, g_cache=g, pending_lens=pending)

                def export():
                    api.kda_step_fold_materialize(
                        **state, state_batch_indices=dst_buf, export_record_indices=rec_buf
                    )

                # Warm up and capture once on the compact multi-row launch path.
                export()
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    export()

                # Replay 1: active (duplicate destination + pending-record fan-out to
                # distinct checkpoints + masked entries + multi-row per block).
                for r in range(active_n):
                    pending[:, r, :] = 0 if (r % 5 == 0) else (r % 4) + 1
                if api._C._kda_step_fold_fp64_repair:
                    pending[:, repaired_rec, 0] = 2
                dst_1 = list(range(active_n)) + [0, active_n + 8, active_n + 9, -1, -1]
                rec_1 = list(range(active_n)) + [0, 1, repaired_rec, -1, 1]
                dst_buf.copy_(torch.tensor(dst_1, device="cuda", dtype=torch.int32))
                rec_buf.copy_(torch.tensor(rec_1, device="cuda", dtype=torch.int32))
                self._assert_materialize_matches_ref(
                    h, d, k, g, pending, dst_1, rec_1, dtype, graph.replay
                )

                # Replay 2: refill pending before fully-masked replay so any stale
                # compacted rows or counter would cause an observable failure.
                for r in range(active_n):
                    pending[:, r, :] = 1 if (r % 2 == 0) else 2
                if api._C._kda_step_fold_fp64_repair:
                    pending[:, repaired_rec, 0] = 2
                h_snap, p_snap = h.clone(), pending.clone()
                dst_buf.fill_(-1)
                rec_buf.fill_(-1)
                graph.replay()
                self.assertTrue(torch.equal(h, h_snap))
                self.assertTrue(torch.equal(pending, p_snap))
                del h_snap, p_snap

                # Replay 3: active again on shifted slots with pending-record fan-out
                # (verifies compact table rebuild).
                dst_3 = list(range(active_n, active_n + 8)) + list(range(0, active_n - 8)) + [
                    active_n, active_n + 10, active_n + 11, -1, -1,
                ]
                rec_3 = list(range(active_n)) + [0, 1, repaired_rec, -1, 2]
                dst_buf.copy_(torch.tensor(dst_3, device="cuda", dtype=torch.int32))
                rec_buf.copy_(torch.tensor(rec_3, device="cuda", dtype=torch.int32))
                self._assert_materialize_matches_ref(
                    h, d, k, g, pending, dst_3, rec_3, dtype, graph.replay
                )

                del graph, state, h, d, k, g, pending, dst_buf, rec_buf
