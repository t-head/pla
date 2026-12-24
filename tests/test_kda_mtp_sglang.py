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

"""KDA MTP (SGLang spec-decode) correctness test (xtest entry) -- caselist driven + per-sub-case report.

The two entries under test (the verify / commit stages of Kimi-K3 KDA MTP):

  * ``pla.decode.kda_mtp_sglang.fused_kda_decode_mtp_dspark``
    verify (CACHE_RING): computes the attention output and writes back 4 ``replayssm_*`` rings and 3 sets of
    conv-window snapshots for the commit stage to consume. ``recurrent_state`` must be read-only.
  * ``pla.decode.kda_mtp_sglang.commit_kda_replayssm_after_verify``
    commit exact-fold: replays each request's accepted prefix into the fp32 checkpoint (in place,
    one launch covering all layers), and rolls the conv state back according to ``last_correct_step_indices``
    to the last accepted step (a pure copy, required to be byte-for-byte equal).

## Relation to scripts/decode/kda_mtp_sglang/test_correctness.py

The fp64/fp32 oracle (``verify_reference`` / ``fold_reference``), input construction (``Cfg`` /
``build_verify_inputs`` / ``build_commit_inputs``), the conv scatter reference
(``conv_scatter_reference``) and the tolerances TOL_BF16=6e-3 / TOL_FP32=5e-6 are **all reused** from that
script; this file does not rewrite the reference -- those criteria were checked item by item against the H20 original, and a second copy would inevitably drift.

## Which shapes to run (following scripts/prefill/flashkdapro/e2e_kimi_k3.py)

The original script's shapes are hand-written ((4,4),(8,12)) and ((4,2),(8,4)); here they come from OpForge's
decode KDA caselist to reflect the real serving distribution:

  * batch -- parse every ``batch_size`` of the caselist, take ``--max-bs-cases`` representative values by quantile,
    then truncate by ``--bs-cap``. Truncation is necessary: verify allocates bs*(1+num_spec) tokens
    and bs+2 fp32 state slots (H*128*128*4 bytes/slot) at once, and the fp64 oracle is a per-step
    python loop, so bs in the hundreds would both OOM and never finish.
  * head -- take the caselist ``num_heads_qk`` (heads per card) and add the typical K3 dspark value
    12. The MTP kernel supports DK=64/128 and DV=128; H is not limited by an instantiation set,
    so the real caselist values can be used directly, unlike mega fusion which has to pick from its supported set.
  * layer -- an axis only on the fold side, taken from ``--layers`` (default 2,4); production has 69 layers, but fold
    correctness does not depend on the layer count (each layer replays independently); it only affects how many layers one launch covers.

## Output

Markers are printed per sub-case following the tests/case_report.py protocol; acompute.PLAResultParser turns
each of verify/fold/padding/track into its own ES record and JUnit testcase row.

Usage (inside the container, from the repo root; must be run as a plain script):

    python tests/test_kda_mtp_sglang.py
    python tests/test_kda_mtp_sglang.py --phase fold --layers 2,4,69
    python tests/test_kda_mtp_sglang.py --caselist caselist/decode/Kimi-Linear-48B-A3B_decode_tp2_kvlimit_200GB_model_len_128K_kda_op.list
"""
import argparse
import os
import sys

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_TESTS_DIR)
# Same as test_kda_decode_mega.py: never add the repo root to sys.path, otherwise the source tree's pla/
# shadows the installed package with its build artifacts.
_MTP_DIR = os.path.join(_REPO_ROOT, "scripts", "decode", "kda_mtp_sglang")
for _p in (_TESTS_DIR, _MTP_DIR, os.path.join(_MTP_DIR, "private")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch  # noqa: E402

from case_report import CaseReporter  # noqa: E402
from utils import read_cmds_from_file  # noqa: E402

from _common import Cfg, SpecState, build_commit_inputs, build_verify_inputs, index_view, layout_copy  # noqa: E402
from _reference import fmt, fold_reference, score, verify_reference  # noqa: E402

# run_cuda / run_commit / conv_scatter_reference / tolerances all come from the manual script, see the file header
import test_correctness as ref  # noqa: E402

DEFAULT_CASELIST = ("caselist/decode/"
                    "Kimi-Linear-48B-A3B_decode_tp1_kvlimit_200GB_model_len_128K_kda_op.list")
K3_TYPICAL_HEADS = 12       # Kimi-K3 dspark heads per card
NUM_SPEC = 7                # gamma=7 -> draft_token_num=8, same as production
ONORM_EPS = 1e-5            # Kimi-K3.1 rms_norm_eps
# (batch, heads, num_spec) for the fused output norm. Under the norm split
# heuristic these cover every launch the verify host picks: the stepwise kernel
# with its value rows split over 8/4/2 CTAs (fp32 staging + norm epilogue) and
# unsplit (in-CTA norm), and the generic kernel (windows > 8) split in two and
# unsplit (always staged).
ONORM_CASES = (
    (1, 12, 7), (4, 12, 7), (16, 12, 7), (64, 12, 7),
    (1, 12, 4), (2, 12, 4), (8, 12, 4),
    (2, 12, 5),
    (4, 12, 9), (32, 12, 9),
    (2, 96, 7),
    # 810E two-step projection and the two four-step resident-wave boundaries.
    (2, 12, 1), (7, 6, 1), (261, 6, 3), (25, 96, 3),
)


def collect_bs(caselist_path, k, cap):
    """Take k representative values from the caselist batch_size distribution and truncate by cap (see the file header)."""
    cases = read_cmds_from_file(caselist_path)
    values = sorted({int(c["batch_size"]) for c in cases if "batch_size" in c})
    values = [v for v in values if 0 < v <= cap]
    if not values:
        raise ValueError(
            f"no case with batch_size<={cap} in the caselist: {caselist_path}")
    if k >= len(values):
        return values
    if k <= 1:
        return [values[-1]]
    return sorted({values[round(i * (len(values) - 1) / (k - 1))] for i in range(k)})


def collect_heads(caselist_path):
    """Heads per card from the caselist, plus the typical K3 value 12."""
    cases = read_cmds_from_file(caselist_path)
    heads = {int(c["num_heads_qk"]) for c in cases if "num_heads_qk" in c}
    heads.add(K3_TYPICAL_HEADS)
    return sorted(heads)


def _judge(rep, got, want, name, tol, failures):
    """Compare a group of tensors, one info line; record into failures if out of tolerance."""
    s = score(got, want, name)
    ok = s["finite"] and s["max_rel"] <= tol
    rep.info(f"  Max diff {fmt(s)} tol={tol:.0e} -> {'OK' if ok else 'FAIL'}")
    if not ok:
        failures.append(f"{name} max_rel={s['max_rel']:.3e}>tol={tol:.0e}")
    return ok


def _judge_equal(rep, got, want, name, failures):
    """Byte-for-byte equality (the conv rollback is a pure copy; any difference is a bug)."""
    ok = torch.equal(got, want)
    rep.info(f"  {name} byte-identical={ok} -> {'OK' if ok else 'FAIL'}")
    if not ok:
        failures.append(f"{name} not byte-identical")
    return ok


# ---------------------------------------------------------------------------
# verify
# ---------------------------------------------------------------------------
def case_verify(rep, bs, heads, num_spec=NUM_SPEC, index_dtype=torch.int32,
                onorm_eps=None, key_dim=128, layout=None):
    split = layout == "split"
    cfg = Cfg(bs=bs, num_spec=num_spec, heads=heads, key_dim=key_dim, onorm=onorm_eps is not None,
              ring_len=8 if split else max(16, num_spec + 1))
    vi = build_verify_inputs(cfg)
    if layout in ("packed", "split"):
        # Match the split QKV and width-major convolution views in SGLang.
        widths = [heads * d for d in (key_dim, key_dim, 128)]
        if split:
            qkg = torch.cat([vi[s].flatten(2) for s in ("x_q", "x_k", "g")], -1)
            vi["x_q"], vi["x_k"], vi["g"] = qkg.view(1, cfg.T, 3, heads, key_dim).unbind(2)
            cv = vi["x_v"].new_empty((1, cfg.T, widths[2] + 32))
            vi["x_v"] = cv[..., 32:].view_as(vi["x_v"]).copy_(vi["x_v"])
        else:
            qkv = torch.cat([vi["x_" + s].flatten(2) for s in "qkv"], -1)
            for s, part in zip("qkv", qkv.split(widths, dim=-1)):
                vi["x_" + s] = part.view(1, cfg.T, heads, -1)
        for prefix in ("cs_", "intermediate_conv_"):
            pool = torch.cat([vi[prefix + s].transpose(-2, -1) for s in "qkv"], -1)
            if split and prefix == "intermediate_conv_":
                pool = torch.nn.functional.pad(pool, (0, 0, 0, 0, 0, 8 - cfg.draft_token_num))
            for s, part in zip("qkv", pool.split(widths, dim=-1)):
                vi[prefix + s] = part.transpose(-2, -1)
    if onorm_eps is not None:
        vi["onorm_eps"] = onorm_eps
    for key in ("ssm_state_indices", "intermediate_state_indices", "cu_seqlens"):
        vi[key] = vi[key].to(index_dtype)
    rs = vi["recurrent_state"]
    before = rs.clone()
    conv_before = {key: vi[key].clone() for key in ("cs_q", "cs_k", "cs_v")}
    expect = verify_reference(vi, cfg)
    out = ref.run_cuda(vi, cfg)
    torch.cuda.synchronize()
    n, b = cfg.bs, cfg.draft_token_num

    rep.info(f"batch_size:{bs}, num_heads:{heads}, num_spec:{num_spec}, "
             f"draft_token_num:{b}, T:{cfg.T}, index_dtype:{index_dtype}, "
             f"onorm_eps:{onorm_eps}")
    failures = []
    _judge(rep, out, expect["out"], "out (bf16)", ref.TOL_BF16, failures)
    _judge(rep, vi["replayssm_rawv"][:n, :, :b], expect["ring_rawv"][:n, :, :b],
           "ring_rawv", ref.TOL_BF16, failures)
    _judge(rep, vi["replayssm_rawk"][:n, :, :b], expect["ring_rawk"][:n, :, :b],
           "ring_rawk", ref.TOL_BF16, failures)
    _judge(rep, vi["replayssm_g"][:n, :, :b], expect["ring_g"][:n, :, :b],
           "ring_g", ref.TOL_FP32, failures)
    _judge(rep, vi["replayssm_beta"][:n, :, :b], expect["ring_beta"][:n, :, :b],
           "ring_beta", ref.TOL_FP32, failures)
    _judge(rep, vi["intermediate_conv_q"][:n, :b], expect["ic_q"][:n, :b],
           "conv_win_q", ref.TOL_BF16, failures)
    _judge(rep, vi["intermediate_conv_k"][:n, :b], expect["ic_k"][:n, :b],
           "conv_win_k", ref.TOL_BF16, failures)
    _judge(rep, vi["intermediate_conv_v"][:n, :b], expect["ic_v"][:n, :b],
           "conv_win_v", ref.TOL_BF16, failures)

    if split:
        for key in ("intermediate_conv_q", "intermediate_conv_k", "intermediate_conv_v"):
            tail = vi[key][:, b:]
            if tail.numel():
                _judge_equal(rep, tail, torch.zeros_like(tail), key + " unused steps", failures)

    # recurrent_state is read-only: the verify stage must never modify the checkpoint in place, otherwise commit's
    # exact-fold would replay from an already polluted starting point.
    _judge_equal(rep, rs, before, "recurrent_state read-only", failures)
    for key, saved in conv_before.items():
        _judge_equal(rep, vi[key], saved, f"{key} read-only", failures)
    ref.run_cuda(vi, cfg)
    torch.cuda.synchronize()
    _judge_equal(rep, rs, before, "repeated verify recurrent_state read-only", failures)
    graph_out = torch.empty_like(out)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        ref.run_cuda(vi, cfg, graph_out)
    graph.replay()
    torch.cuda.synchronize()
    _judge_equal(rep, graph_out, out, "graph output matches eager", failures)
    _judge_equal(rep, rs, before, "graph recurrent_state read-only", failures)
    for key, saved in conv_before.items():
        _judge_equal(rep, vi[key], saved, f"graph {key} read-only", failures)
    return failures


def case_verify_padding(rep, heads, num_spec=NUM_SPEC, index_dtype=torch.int32,
                        onorm_eps=None, key_dim=128):
    """Padding requests with slot=-1: their rows must be all zero and must not read/write wild addresses."""
    cfg = Cfg(bs=4, num_spec=num_spec, heads=heads, key_dim=key_dim, onorm=onorm_eps is not None,
              ring_len=max(16, num_spec + 1))
    vi = build_verify_inputs(cfg)
    if onorm_eps is not None:
        vi["onorm_eps"] = onorm_eps
    for key in ("ssm_state_indices", "intermediate_state_indices", "cu_seqlens"):
        vi[key] = vi[key].to(index_dtype)
    vi["ssm_state_indices"] = vi["ssm_state_indices"].clone()
    vi["ssm_state_indices"][-1] = -1
    pb = int(vi["cu_seqlens"][cfg.bs - 1])
    pe = int(vi["cu_seqlens"][cfg.bs])
    out = ref.run_cuda(vi, cfg)
    torch.cuda.synchronize()
    ok = bool((out[0, pb:pe] == 0).all())
    rep.info(f"batch_size:4, num_heads:{heads}, padded rows [{pb},{pe}) all-zero={ok}")
    return [] if ok else [f"padded rows not zero (rows {pb}..{pe})"]


# ---------------------------------------------------------------------------
# fold (commit)
# ---------------------------------------------------------------------------
def case_fold(rep, bs, heads, layers, key_dim=128, num_spec=NUM_SPEC, strided_rings=False, ring_len=16):
    cfg = Cfg(bs=bs, num_spec=num_spec, heads=heads, layers=layers, key_dim=key_dim, ring_len=ring_len)
    ci = build_commit_inputs(cfg)
    if key_dim == 64:
        # Include both an empty prefix (no state or conv writes) and the full window.
        lengths = torch.arange(bs, device=cfg.device, dtype=torch.int32) % (cfg.draft_token_num + 1)
        ci["accept_lens"] = lengths
        ci["last_correct_step_indices"] = lengths.long() - 1
    if strided_rings:
        for key in ("rawk", "rawv", "gk", "beta"):
            ci[key] = layout_copy(ci[key], "inner", stacked=True)[0]
    want = fold_reference(ci, cfg)
    conv_want = ref.conv_scatter_reference(ci)
    got = ref.run_commit(ci, ci["temporal"].clone())

    rep.info(f"batch_size:{bs}, num_heads:{heads}, layers:{layers}, "
             f"num_spec:{num_spec}, key_dim:{key_dim}")
    failures = []
    _judge(rep, got.temporal, want, f"fold bs={bs} L={layers}",
           ref.TOL_FP32, failures)
    _judge_equal(rep, got.conv[0], conv_want, "conv rollback", failures)
    return failures


def case_fold_track(rep, heads):
    """HAS_TRACK path: snapshot the intermediate state of a given accepted step into a spare slot."""
    cfg = Cfg(bs=2, num_spec=NUM_SPEC, heads=heads, layers=2)
    accept = torch.tensor([3, 5], device="cuda", dtype=torch.int32)
    ci = build_commit_inputs(cfg, accept_lens=accept)
    track_idx = torch.tensor([2, 3], device="cuda", dtype=torch.int32)
    track_step = torch.tensor([1, 3], device="cuda", dtype=torch.int32)

    want = fold_reference(ci, cfg)
    partial_ci = dict(ci)
    partial_ci["temporal"] = ci["temporal"].clone()
    partial_ci["accept_lens"] = track_step + 1
    partial = fold_reference(partial_ci, cfg)
    for n, dst in enumerate(track_idx.tolist()):
        want[:, dst] = partial[:, n]
    conv_want = ref.conv_scatter_reference(ci, track_idx, track_step)

    got = ref.run_commit(ci, ci["temporal"].clone(), track_idx, track_step)
    rep.info(f"batch_size:2, num_heads:{heads}, layers:2, "
             f"accept_lens:[3,5], track_step:[1,3]")
    failures = []
    _judge(rep, got.temporal, want, "fold HAS_TRACK", ref.TOL_FP32, failures)
    _judge_equal(rep, got.conv[0], conv_want, "track conv", failures)
    return failures


def case_layout(rep, stage, *args):
    if stage == "verify":
        from test_verify_layouts import run_state_case
        run_state_case(*args)
    elif stage == "m890_lazy_s2":
        from test_verify_layouts import run_split_case
        symbol = (r"verify_steps_kernel<2,\s*1,\s*false,\s*[^,]*(?:\)(?:1|13)|::kNorm(?:Tc02S2)?),\s*false,\s*float,"
                  r"|verify_steps_kernelILi2ELi1ELb0ELNS_3OutE(?:1|13)ELb0Ef")
        run_split_case(23, 24, steps=2, layout="packed_qkv", onorm=True, expected_symbol=symbol)
    elif stage == "m890_prepared_s16":
        from test_verify_layouts import run_m890_prepared_s16
        run_m890_prepared_s16()
    elif stage == "packed_six_verify":
        from test_verify_layouts import run_split_case
        run_split_case(*args, steps=6, layout="packed_qkv", high_words=True)
    else:
        from test_commit_layouts import (run_mapped_case, run_ring_case, run_conv_case,
                                         run_no_tracking_case, run_joint_rollback_case)
        {"fold": run_mapped_case, "ring": run_ring_case, "conv": run_conv_case,
         "no_tracking": run_no_tracking_case, "joint_rollback": run_joint_rollback_case}[stage](*args)
    return []


def case_compatibility(rep, key_dim=128):
    from pla.decode import kda_mtp_sglang as old, kda_replayssm_sglang as new
    assert old._C is new._C
    assert old.fused_kda_decode_mtp_dspark is new.fused_kda_decode_mtp_dspark
    cfg = Cfg(bs=2, heads=2, num_spec=3, onorm=False, key_dim=key_dim)
    vi = build_verify_inputs(cfg)
    expected = old.fused_kda_decode_mtp_dspark(**vi)
    actual = new.fused_kda_decode_mtp_dspark(**dict(vi, scale=None), replayssm_ring_indices=None)
    assert torch.equal(actual, expected), "explicit None verify compatibility"
    raw_out = torch.empty_like(actual)
    args = [vi[k] for k in ("x_q", "x_k", "x_v", "g", "beta", "w_q", "w_k",
                           "w_v", "cs_q", "cs_k", "cs_v", "A_log", "dt_bias",
                           "recurrent_state")]
    args += [raw_out] + [vi[k] for k in (
        "intermediate_conv_q", "intermediate_conv_k", "intermediate_conv_v",
        "replayssm_rawv", "replayssm_rawk", "replayssm_g", "replayssm_beta",
        "ssm_state_indices", "intermediate_state_indices", "cu_seqlens")]
    old._C.verify_dspark(*args, vi["scale"], vi["lower_bound"])
    assert torch.equal(raw_out, expected), "old positional verify binding"
    ci = build_commit_inputs(cfg)
    initial = ci["temporal"].clone()
    old_state = ref.run_commit(ci, initial.clone())
    direct = SpecState.from_commit_inputs(dict(ci, temporal=initial.clone(),
                                              conv=[ci["conv"][0].clone()]))
    result = new.commit_kda_replayssm_after_verify(
        spec_state=direct, state_batch_indices=ci["state_batch_indices"],
        accept_lens=ci["accept_lens"],
        last_correct_step_indices=ci["last_correct_step_indices"],
        ring_indices=None, src_indices_raw=None)
    assert result is None and torch.equal(direct.temporal, old_state.temporal)
    assert torch.equal(direct.conv[0], old_state.conv[0])
    raw_state = initial.clone()
    old._C.fold_all_layers(raw_state, ci["rawv"], ci["rawk"], ci["gk"], ci["beta"],
                           ci["state_batch_indices"], ci["accept_lens"],
                           None, None, cfg.heads, -1)
    assert torch.equal(raw_state, old_state.temporal), "old positional fold binding"
    raw_conv = ci["conv"][0].clone()
    old._C.conv_window_scatter(raw_conv, ci["intermediate_conv_window"][0],
                              ci["state_batch_indices"], ci["last_correct_step_indices"])
    assert torch.equal(raw_conv, old_state.conv[0]), "old positional scatter binding"
    oracle = verify_reference(vi, cfg)
    minimal = {k: v for k, v in vi.items()
               if not k.startswith(("replayssm_", "intermediate_conv_"))}
    minimal_oracle = verify_reference(minimal, cfg)
    assert torch.equal(minimal_oracle["out"], oracle["out"]), "legacy oracle inputs"
    for name in ("ring_rawv", "ring_rawk", "ring_g", "ring_beta", "ic_q", "ic_k", "ic_v"):
        assert torch.equal(minimal_oracle[name][:cfg.bs], oracle[name][:cfg.bs]), name
    return []


def case_lifecycle(rep, dtype, ring_layout="independent", key_dim=128):
    from pla.decode.kda_replayssm_sglang import commit_kda_replayssm_after_verify
    cfg = Cfg(bs=2, pool=8, ring_pool=4, scratch_pool=7, heads=2, layers=2,
              num_spec=3, ring_len=8, checkpoint_dtype=dtype, onorm=False, key_dim=key_dim)
    ci = build_commit_inputs(cfg)
    for key in ("conv", "intermediate_conv_window"):
        if key_dim == 64:
            widths = [cfg.heads * d for d in (64, 64, 128)]
            ci[key] = list(ci[key][0].split(widths, dim=-2))
        else:
            ci[key] = [ci[key][0].clone() for _ in "qkv"]
    ci["temporal"], state_storage, state_mask = layout_copy(ci["temporal"], "envelope", True)
    state_storage_before = state_storage.clone()
    if ring_layout == "independent":
        slots = index_view([4, 1])
        rings = index_view([2, 0])
    else:
        storage = torch.tensor([2, -1, 1, 0], device="cuda", dtype=torch.int64)
        slots = storage[::2]
        rings = slots if ring_layout == "identical" else storage[::3]
        assert slots.data_ptr() == rings.data_ptr()
        assert (slots is rings) == (slots.stride() == rings.stride())
    ci["state_batch_indices"] = slots
    ci["ring_indices"] = rings
    ci["src_indices_raw"] = index_view([5, 3])
    ci["accept_lens"] = index_view([4, 2])
    ci["last_correct_step_indices"] = index_view([3, 1])
    tracks, track_steps = index_view([6, 7]), index_view([1, 0])
    state = SpecState.from_commit_inputs(ci)
    state.conv = [t.transpose(-1, -2) for t in state.conv]
    state.intermediate_conv_window = [t.transpose(-1, -2) for t in state.intermediate_conv_window]
    inputs = []
    for layer in range(cfg.layers):
        vi = build_verify_inputs(cfg)
        vi["recurrent_state"] = ci["temporal"][layer]
        for name, key in (("rawv", "rawv"), ("rawk", "rawk"), ("g", "gk"), ("beta", "beta")):
            vi[f"replayssm_{name}"] = ci[key][layer]
        for group, name in enumerate("qkv"):
            vi[f"cs_{name}"] = ci["conv"][group][layer]
            vi[f"intermediate_conv_{name}"] = ci["intermediate_conv_window"][group][layer]
        vi["ssm_state_indices"] = ci["state_batch_indices"]
        vi["replayssm_ring_indices"] = ci["ring_indices"]
        vi["intermediate_state_indices"] = ci["src_indices_raw"]
        inputs.append(vi)
    outputs = [torch.empty_like(vi["x_v"]) for vi in inputs]
    kwargs = dict(spec_state=state, state_batch_indices=ci["state_batch_indices"],
                  ring_indices=ci["ring_indices"], src_indices_raw=ci["src_indices_raw"],
                  accept_lens=ci["accept_lens"],
                  last_correct_step_indices=ci["last_correct_step_indices"],
                  mamba_track_indices=tracks, mamba_steps_to_track=track_steps)
    failures = []
    before = ci["temporal"].clone()
    for vi, out in zip(inputs, outputs):
        if ring_layout != "independent":
            expected_ring = verify_reference(vi, cfg)["ring_rawv"]
        ref.run_cuda(vi, cfg, out)
        if ring_layout != "independent":
            _judge(rep, vi["replayssm_rawv"], expected_ring, "verify ring writes",
                   ref.TOL_BF16, failures)
    _judge_equal(rep, ci["temporal"], before, "verify checkpoint read-only", failures)
    want = fold_reference(ci, cfg, track_idx=tracks, track_step=track_steps)
    conv_wants = [ref.conv_scatter_reference(dict(ci, conv=[dst],
                       intermediate_conv_window=[src]), tracks, track_steps)
                  for dst, src in zip(ci["conv"], ci["intermediate_conv_window"])]
    commit_kda_replayssm_after_verify(**kwargs)
    selected = slots.tolist() + tracks.tolist()
    spare = sorted(set(range(cfg.slots)) - set(selected))
    _judge_equal(rep, ci["temporal"][:, spare], before[:, spare], "lifecycle spare state", failures)
    _judge(rep, ci["temporal"][:, selected], want[:, selected], "lifecycle checkpoint",
           ref.TOL_BF16 if dtype == torch.bfloat16 else ref.TOL_FP32, failures)
    for group, expected in enumerate(conv_wants):
        _judge_equal(rep, ci["conv"][group], expected, "lifecycle conv rollback", failures)
    for vi, out in zip(inputs, outputs):
        oracle = verify_reference(vi, cfg)
        ref.run_cuda(vi, cfg, out)
        _judge(rep, out, oracle["out"], "next verify", ref.TOL_BF16, failures)
    tensors = [ci["temporal"], ci["rawv"], ci["rawk"], ci["gk"], ci["beta"],
               *ci["conv"], *ci["intermediate_conv_window"]]
    saved = [t.clone() for t in tensors]

    def cycle():
        for vi, out in zip(inputs, outputs):
            ref.run_cuda(vi, cfg, out)
        commit_kda_replayssm_after_verify(**kwargs)
        for vi, out in zip(inputs, outputs):
            ref.run_cuda(vi, cfg, out)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        cycle()
    slot_values = [1, 4] if ring_layout == "independent" else [1, 3]
    ring_values = [0, 2] if ring_layout == "independent" else [1, 2]
    slots.copy_(slots.new_tensor(slot_values))
    if rings is not slots:
        rings.copy_(rings.new_tensor(ring_values))
    for tensor, values in ((ci["src_indices_raw"], [3, 5]),
                           (ci["accept_lens"], [1, 3]), (ci["last_correct_step_indices"], [0, 2]),
                           (tracks, [7, 6]), (track_steps, [0, 1])):
        tensor.copy_(torch.tensor(values, device="cuda"))
    for t, initial in zip(tensors, saved):
        t.copy_(initial)
    cycle()
    eager = [t.clone() for t in (*tensors, *outputs)]
    for t, initial in zip(tensors, saved):
        t.copy_(initial)
    graph.replay()
    torch.cuda.synchronize()
    for t, expected in zip((*tensors, *outputs), eager):
        _judge_equal(rep, t, expected, "dynamic lifecycle Graph", failures)
    if ring_layout != "independent":
        # The state pool has eight rows and the ring has four. Check the
        # captured mapping after a change to a valid state but invalid ring,
        # then distinguish a padding slot from an invalid explicit ring row.
        for invalid in (cfg.ring_rows, (1 << 32) + 1, 1 - (1 << 32)):
            rings[1] = invalid
            for out in outputs:
                out.fill_(7)
            checkpoint = ci["temporal"][:, [3, 4, 6]].clone()
            graph.replay()
            for out in outputs:
                tail = out[:, cfg.draft_token_num:]
                value = 0 if rings is slots and invalid != cfg.ring_rows else 7
                _judge_equal(rep, tail, torch.full_like(tail, value), "guarded verify row", failures)
            _judge_equal(rep, ci["temporal"][:, [3, 4, 6]], checkpoint,
                         "guarded fold and tracking rows", failures)
    _judge_equal(rep, state_storage[~state_mask], state_storage_before[~state_mask],
                 "lifecycle state holes", failures)
    return failures


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--caselist", default=DEFAULT_CASELIST,
                    help="decode KDA caselist used for the batch/head distribution (relative to the repo root)")
    ap.add_argument("--phase", choices=["all", "verify", "fold"], default="all")
    ap.add_argument("--num-specs", default="7",
                    help="comma-separated verify draft counts; 0..7 exercise every fast-path window")
    ap.add_argument("--index-dtypes", default="int32",
                    help="comma-separated verify index dtypes: int32,int64")
    ap.add_argument("--max-bs-cases", type=int, default=3,
                    help="how many batch representative values to take from the caselist (default 3)")
    ap.add_argument("--bs-cap", type=int, default=64,
                    help="batch cap: the fp64 oracle is a per-step python loop, "
                         "anything larger both OOMs and never finishes (default 64)")
    ap.add_argument("--layers", default="2,4",
                    help="number of KDA layers on the fold side (default 2,4; production has 69, correctness does not depend on it)")
    args = ap.parse_args()

    caselist_path = args.caselist if os.path.isabs(args.caselist) \
        else os.path.join(_REPO_ROOT, args.caselist)
    if not os.path.isfile(caselist_path):
        print(f"ERROR: caselist does not exist: {caselist_path}", file=sys.stderr)
        return 2

    bs_list = collect_bs(caselist_path, args.max_bs_cases, args.bs_cap)
    heads_list = collect_heads(caselist_path)
    layers_list = [int(x) for x in args.layers.split(",") if x.strip()]
    num_specs = [int(x) for x in args.num_specs.split(",") if x.strip()]
    dtype_names = [x.strip() for x in args.index_dtypes.split(",") if x.strip()]
    if not num_specs or any(x < 0 for x in num_specs):
        ap.error("--num-specs must contain non-negative integers")
    if not dtype_names or any(x not in ("int32", "int64") for x in dtype_names):
        ap.error("--index-dtypes must contain int32 and/or int64")

    # List all cases first so the reporter can print the correct i/N
    plan = []
    if args.phase in ("all", "verify"):
        for steps in range(2, 11):
            eps = ONORM_EPS if steps % 2 else None
            plan.append(("verify", f"verify_DK64_S{steps}", case_verify,
                         (2, 4, steps - 1, torch.int32, eps, 64)))
            plan.append(("verify", f"verify_packed_DK64_S{steps}", case_verify,
                         (2, 4, steps - 1, torch.int64, eps, 64, "packed")))
        for steps in (2, 7, 8):
            plan.append(("verify", f"verify_DK64_split_L8_S{steps}", case_verify,
                         (3, 4, steps - 1, torch.int32, ONORM_EPS if steps == 7 else None, 64, "split")))
        plan.append(("verify", "verify_DK64_recurrent_onorm_S11", case_verify,
                     (2, 4, 10, torch.int32, ONORM_EPS, 64)))
        plan.append(("verify", "verify_DK64_padding", case_verify_padding,
                     (4, 1, torch.int64, 0.0, 64)))
        for num_spec in num_specs:
            for dtype_name in dtype_names:
                dtype = getattr(torch, dtype_name)
                suffix = ("" if num_specs == [NUM_SPEC] and dtype_names == ["int32"]
                          else f"_S{num_spec + 1}_{dtype_name}")
                for h in heads_list:
                    for bs in bs_list:
                        plan.append(("verify", f"verify_H{h}_B{bs}{suffix}",
                                     case_verify, (bs, h, num_spec, dtype)))
                plan.append(("verify", f"verify_padding_H{heads_list[-1]}{suffix}",
                             case_verify_padding, (heads_list[-1], num_spec, dtype)))
        for bs, h, num_spec in ONORM_CASES:
            plan.append(("verify", f"verify_onorm_H{h}_B{bs}_S{num_spec + 1}",
                         case_verify, (bs, h, num_spec, torch.int32, ONORM_EPS)))
        device = torch.cuda.get_device_properties(torch.cuda.current_device())
        if (device.major, device.minor, device.multi_processor_count) == (8, 9, 39):
            plan.append(("verify", "M890_prepared_S16_H12_B31_and_fallbacks", case_layout,
                         ("m890_prepared_s16",)))
            plan.append(("verify", "M890_lazy_S2_H24_B23", case_layout, ("m890_lazy_s2",)))
        for bs, h in ((167, 4), (85, 16)):
            plan.append(("verify", f"verify_packed_S6_H{h}_B{bs}", case_layout,
                         ("packed_six_verify", bs, h)))
        for num_spec in (NUM_SPEC, 9):
            plan.append(("verify", f"verify_onorm_padding_S{num_spec + 1}",
                         case_verify_padding,
                         (K3_TYPICAL_HEADS, num_spec, torch.int32, ONORM_EPS)))
    if args.phase in ("all", "fold"):
        for steps in range(2, 11):
            plan.append(("fold", f"fold_DK64_S{steps}", case_fold,
                         (steps + 1, 4, 2, 64, steps - 1)))
        plan.append(("fold", "fold_DK64_multilayer_L8", case_fold, (9, 4, 37, 64, 7, False, 8)))
        plan.append(("fold", "fold_DK64_full_head", case_fold, (16, 64, 1, 64, 7)))
        plan.append(("fold", "fold_DK64_strided_rings", case_fold, (9, 4, 1, 64, 7, True)))
        for heads in (6, 48, 96):
            plan.append(("fold", f"joint_rollback_masks_H{heads}", case_layout,
                         ("joint_rollback", heads)))
        plan.append(("fold", "joint_rollback_masks_B18_H8", case_layout,
                     ("joint_rollback", 8, 15)))
        plan.append(("fold", "joint_rollback_masks_B129_H8", case_layout,
                     ("joint_rollback", 8, 126)))
        for h in heads_list:
            for bs in bs_list:
                for L in layers_list:
                    plan.append(("fold", f"fold_H{h}_B{bs}_L{L}",
                                 case_fold, (bs, h, L)))
        plan.append(("fold", f"fold_track_H{heads_list[-1]}",
                     case_fold_track, (heads_list[-1],)))

    if args.phase in ("all", "verify"):
        plan.append(("verify", "legacy_bindings_and_None", case_compatibility, ()))
        plan.append(("verify", "legacy_bindings_DK64", case_compatibility, (64,)))
        for dtype in (torch.float32, torch.bfloat16):
            for steps in (*range(1, 9), 9, 16, 32):
                for norm in (False, True):
                    plan.append(("verify", f"typed_verify_{dtype}_S{steps}_norm{norm}",
                                 case_layout, ("verify", dtype, steps, norm)))
            plan.append(("verify", f"inner_ring_verify_{dtype}", case_layout,
                         ("verify", dtype, 4, False, True, 10, torch.int32)))
    if args.phase in ("all", "fold"):
        for layout in ("identical", "different_stride"):
            plan.append(("fold", f"ReplaySSM_lifecycle_ring_{layout}", case_lifecycle,
                         (torch.float32, layout)))
        for dtype in (torch.float32, torch.bfloat16):
            plan.append(("fold", f"ReplaySSM_lifecycle_{dtype}", case_lifecycle, (dtype,)))
            plan.append(("fold", f"ReplaySSM_DK64_lifecycle_{dtype}", case_lifecycle,
                         (dtype, "independent", 64)))
            for layout in ("pitched", "envelope", "unaligned"):
                plan.append(("fold", f"typed_fold_{dtype}_{layout}", case_layout,
                             ("fold", dtype, layout)))
            plan.append(("fold", f"inner_grouped_fold_{dtype}", case_layout,
                         ("fold", dtype, "pitched", 8, True, 10, True, 2, torch.int32, True)))
            plan.append(("fold", f"typed_fold_69_layers_{dtype}", case_layout,
                         ("fold", dtype, "envelope", 1, False, 4, False, 69)))
            for width in range(1, 5):
                for index_dtype in (torch.int32, torch.int64):
                    plan.append(("fold", f"conv_{dtype}_W{width}_{index_dtype}",
                                 case_layout, ("conv", dtype, width, index_dtype)))
        for index_dtype in (torch.int32, torch.int64):
            for stride in (1, 3):
                plan.append(("fold", f"no_tracking_69_layers_{index_dtype}_stride{stride}",
                             case_layout, ("no_tracking", index_dtype, stride)))
                plan.append(("fold", f"no_tracking_69_layers_L32_{index_dtype}_stride{stride}",
                             case_layout, ("no_tracking", index_dtype, stride, 32)))
        for steps in range(1, 33):
            for index_dtype in (torch.int32, torch.int64):
                plan.append(("fold", f"ring_boundary_S{steps}_{index_dtype}",
                             case_layout, ("ring", steps, index_dtype)))

    rep = CaseReporter("kda_mtp_sglang", caselist_path, total=len(plan))
    rep.header()
    print(f"bs from caselist (cap {args.bs_cap}): {bs_list}")
    print(f"heads from caselist (+K3 typical {K3_TYPICAL_HEADS}): {heads_list}")
    print(f"fold layers: {layers_list}")
    print(f"tolerance: bf16 {ref.TOL_BF16:.0e}, fp32 {ref.TOL_FP32:.0e}")

    for _phase, label, fn, fn_args in plan:
        rep.start(label)
        if rep.aborted:
            rep.fail("skipped: an earlier case already brought the device down")
            continue
        with rep.guard():
            torch.cuda.empty_cache()
            failures = fn(rep, *fn_args)
            if failures:
                rep.fail("; ".join(failures[:6]))
            else:
                rep.ok()

    return rep.summary()


if __name__ == "__main__":
    sys.exit(main())
