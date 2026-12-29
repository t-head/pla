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

"""Check native sglang split views against the contiguous verify interface.

Run after building pla.decode.kda_mtp_sglang on each supported PPU product:
    python scripts/decode/kda_mtp_sglang/test_verify_layouts.py

Addressing is the only changed operation, so outputs and every cache must match
bit-for-bit. This complements test_correctness.py's independent fp64 oracle.
"""

import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "private"))

import torch

from _common import Cfg, build_verify_inputs, gpu_banner, index_view, layout_copy
from _reference import score, verify_reference
from pla.decode.kda_mtp_sglang import fused_kda_decode_mtp_dspark


def clone_inputs(inputs):
    return {key: value.clone(memory_format=torch.contiguous_format)
            if isinstance(value, torch.Tensor) else value
            for key, value in inputs.items()}


def kineto_cuda_available():
    if not hasattr(torch, "profiler"):
        return False
    supported = getattr(torch.profiler, "supported_activities", None)
    if supported is None:
        return False
    kineto = getattr(torch.autograd, "kineto_available", None)
    if kineto is not None and not kineto():
        return False
    return torch.profiler.ProfilerActivity.CUDA in supported()


def assert_dispatched_kernel(invoke, pattern):
    if not kineto_cuda_available():
        return False
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        invoke()
        torch.cuda.synchronize()
    kernels = [event.name for event in prof.events()
               if "verify_steps_kernel" in event.name or "verify_kernel" in event.name]
    assert len(kernels) == 1 and re.search(pattern, kernels[0]), (pattern, kernels)
    return True


def run_case(batch, heads, steps):
    cfg = Cfg(bs=batch, heads=heads, num_spec=steps - 1, onorm=False)
    direct = build_verify_inputs(cfg)
    dim = cfg.dim
    # Nontrivial positive slot/scratch mappings, plus one graph-padding request.
    direct["ssm_state_indices"] = torch.arange(
        batch, 0, -1, dtype=torch.int32, device="cuda")
    direct["ssm_state_indices"][-1] = -1
    direct["intermediate_state_indices"] = torch.arange(
        batch, 0, -1, dtype=torch.int32, device="cuda")

    # Keep Q/K/V in one mixed projection, with gaps between successive tokens.
    mixed = torch.cat([direct[f"x_{name}"].reshape(cfg.T, dim)
                       for name in "qkv"], dim=-1)
    for name, part in zip("qkv", mixed.split(dim, dim=-1)):
        direct[f"x_{name}"] = part.view(1, cfg.T, heads, 128)
    # Gate and beta permit a token stride as well.
    gate = torch.zeros(1, cfg.T * 2, heads, 128, dtype=torch.bfloat16, device="cuda")
    beta = torch.zeros(1, cfg.T * 2, heads, dtype=torch.bfloat16, device="cuda")
    gate[:, ::2].copy_(direct["g"])
    beta[:, ::2].copy_(direct["beta"])
    direct["g"], direct["beta"] = gate[:, ::2], beta[:, ::2]

    # sglang stores conv pools [slot, window, Q|K|V].
    conv = torch.cat([direct[f"cs_{name}"].transpose(-1, -2)
                      for name in "qkv"], dim=-1)
    for name, part in zip("qkv", conv.split(dim, dim=-1)):
        direct[f"cs_{name}"] = part.transpose(-1, -2)

    # Scratch has spare rows and steps, including untouched sentinels. Slicing
    # to the current step count retains max-step capacity in the row stride.
    window = torch.full((cfg.slots, steps + 2, 3, 3 * dim), 7,
                        dtype=torch.bfloat16, device="cuda")
    for name, part in zip("qkv", window[:, :steps].split(dim, dim=-1)):
        direct[f"intermediate_conv_{name}"] = part.transpose(-1, -2)
    contiguous = clone_inputs(direct)
    readonly = [mixed, gate, beta, conv, direct["recurrent_state"]]
    before = [value.clone() for value in readonly]
    expected_window = window.clone()

    expected_out = fused_kda_decode_mtp_dspark(**contiguous)
    direct_out = fused_kda_decode_mtp_dspark(**direct)
    torch.cuda.synchronize()
    assert torch.equal(direct_out, expected_out), "strided output differs"
    assert torch.count_nonzero(direct_out[:, -steps:]).item() == 0, "padding output"
    assert direct_out.is_contiguous(), "default output layout"
    for name, part in zip("qkv", expected_window[:, :steps].split(dim, dim=-1)):
        part.transpose(-1, -2).copy_(contiguous[f"intermediate_conv_{name}"])
    assert torch.equal(window, expected_window), "window or untouched scratch differs"
    for name in ("rawv", "rawk", "g", "beta"):
        key = f"replayssm_{name}"
        assert torch.equal(direct[key], contiguous[key]), f"{key} differs"
    for old, value in zip(before, readonly):
        assert torch.equal(old, value), "verify mutated an input or persistent state"

    # Replay uses the same native views and must preserve padding/spare storage.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fused_kda_decode_mtp_dspark(**direct, out=direct_out)
    for _ in range(2):
        graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(direct_out, expected_out), "graph output differs"
    assert torch.equal(window, expected_window), "graph scratch differs"
    for name in ("rawv", "rawk", "g", "beta"):
        key = f"replayssm_{name}"
        assert torch.equal(direct[key], contiguous[key]), f"graph {key} differs"
    for old, value in zip(before, readonly):
        assert torch.equal(old, value), "graph mutated an input or persistent state"
    if steps == 4 and batch * heads >= 4096:
        for name in ("w_q", "w_k", "w_v"):
            alternate = dict(direct)
            weight = direct[name]
            alternate[name] = torch.empty(
                weight.numel() + 1, dtype=weight.dtype, device=weight.device
            )[1:].view_as(weight).copy_(weight)
            fallback_out = fused_kda_decode_mtp_dspark(**alternate)
            error = (fallback_out.float() - expected_out.float()).abs().max().item()
            assert error <= 6e-3 * expected_out.float().abs().max().item(), (name, error)
            assert torch.equal(window, expected_window), f"unaligned {name}: scratch"
            for key in ("rawv", "rawk", "g", "beta"):
                tensor_name = f"replayssm_{key}"
                actual, expected = alternate[tensor_name], contiguous[tensor_name]
                error = (actual.float() - expected.float()).abs().max().item()
                tol = 6e-3 if key in ("rawv", "rawk") else 5e-6
                assert error <= tol * expected.float().abs().max().item(), (name, key, error)
        for old, value in zip(before, readonly):
            assert torch.equal(old, value), "alignment fallback mutated an input"
    print(f"PASS B={batch} H={heads} T={steps}: exact outputs/rings/windows, "
          "read-only inputs/state, padding/spare scratch, graph replay, alignment fallback")


def run_state_case(dtype, steps, onorm=False, inner=False, ring_rows=4,
                   index_dtype=torch.int64):
    cfg = Cfg(bs=3, pool=8, ring_pool=ring_rows, scratch_pool=7, heads=2,
              num_spec=steps - 1, ring_len=max(steps, 16), onorm=onorm,
              checkpoint_dtype=dtype)
    direct = build_verify_inputs(cfg)
    direct["ssm_state_indices"] = index_view([4, 1, -1], index_dtype)
    direct["replayssm_ring_indices"] = index_view([2, 0, -1], index_dtype)
    direct["intermediate_state_indices"] = index_view([5, 3, -1, 6], index_dtype)
    direct["cu_seqlens"] = index_view([0, steps, 2 * steps, 3 * steps], index_dtype)
    guarded = []
    for key in ("recurrent_state", "replayssm_rawv", "replayssm_rawk",
                "replayssm_g", "replayssm_beta", "intermediate_conv_q",
                "intermediate_conv_k", "intermediate_conv_v"):
        layout = "inner" if inner and key.startswith("replayssm_") else "pitched"
        direct[key], storage, mask = layout_copy(direct[key], layout)
        guarded.append((storage, mask, storage.clone()))
    initial = clone_inputs(direct)
    oracle = verify_reference(initial, cfg)
    dense = clone_inputs(direct)
    expected = fused_kda_decode_mtp_dspark(**dense)
    got = fused_kda_decode_mtp_dspark(**direct)
    torch.cuda.synchronize()
    error = score(got, oracle["out"], "typed verify")
    assert error["finite"] and error["max_rel"] <= 6e-3, error
    if not inner:
        assert torch.equal(got, expected), "pitched state changed output"
    for name, reference in (("rawv", "ring_rawv"), ("rawk", "ring_rawk"),
                            ("g", "ring_g"), ("beta", "ring_beta")):
        key = f"replayssm_{name}"
        value = direct[key][[2, 0], :, :steps]
        error = score(value, oracle[reference][[2, 0], :, :steps], key)
        assert error["finite"] and error["max_rel"] <= (6e-3 if name in ("rawv", "rawk") else 5e-6), error
        if not inner:
            assert torch.equal(direct[key], dense[key]), key
        spare_rows = [row for row in range(ring_rows) if row not in (2, 0)]
        assert torch.equal(direct[key][spare_rows], initial[key][spare_rows]), "spare ring row"
        assert torch.equal(direct[key][:, :, steps:], initial[key][:, :, steps:]), "spare ring step"
    for name in "qkv":
        key = f"intermediate_conv_{name}"
        assert torch.equal(direct[key], dense[key]), key
    for key in ("recurrent_state", "cs_q", "cs_k", "cs_v"):
        assert torch.equal(direct[key], initial[key]), f"{key} mutated"
    if dtype == torch.bfloat16:
        expanded = clone_inputs(initial)
        expanded["recurrent_state"] = initial["recurrent_state"].float()
        if inner:
            for name in ("rawv", "rawk", "g", "beta"):
                key = f"replayssm_{name}"
                expanded[key] = layout_copy(expanded[key], "inner")[0]
        fp32_out = fused_kda_decode_mtp_dspark(**expanded)
        torch.cuda.synchronize()
        assert torch.equal(got, fp32_out), "BF16 verify did not use exact FP32 expansion"
        for name in ("rawv", "rawk", "g", "beta"):
            assert torch.equal(direct[f"replayssm_{name}"], expanded[f"replayssm_{name}"]), name
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fused_kda_decode_mtp_dspark(**direct, out=got)
    direct["ssm_state_indices"].copy_(torch.tensor([1, -1, 4], device="cuda"))
    direct["replayssm_ring_indices"].copy_(torch.tensor([0, -1, 2], device="cuda"))
    direct["intermediate_state_indices"][:3].copy_(torch.tensor([3, -1, 5], device="cuda"))
    written = [f"replayssm_{n}" for n in ("rawv", "rawk", "g", "beta")]
    written += [f"intermediate_conv_{n}" for n in "qkv"]
    for key in written:
        direct[key].copy_(initial[key])
    eager = fused_kda_decode_mtp_dspark(**direct).clone()
    eager_writes = {key: direct[key].clone() for key in written}
    for key in written:
        direct[key].copy_(initial[key])
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(got, eager), "graph stale state/ring/scratch indices"
    for key in written:
        assert torch.equal(direct[key], eager_writes[key]), f"graph {key}"
    for storage, mask, before in guarded:
        assert torch.equal(storage[~mask], before[~mask]), "wrote a layout hole"
    print(f"PASS verify dtype={dtype} steps={steps} norm={onorm} inner={inner} rows={ring_rows}")


def run_split_case(batch, heads, dtype=torch.float32, steps=4, ring_len=16,
                   layout="packed", index_dtype=torch.int64, onorm=False,
                   high_words=False, guard=None, expected_split=None, expected_symbol=None):
    """Exercise exact split crossover shapes and their device-dynamic fallbacks."""
    cfg = Cfg(bs=batch, heads=heads, num_spec=steps - 1, ring_len=ring_len,
              pool=batch + 4, ring_pool=batch + 5, scratch_pool=batch + 6,
              checkpoint_dtype=dtype, onorm=onorm)
    vi = build_verify_inputs(cfg)
    for name, values in (
        ("ssm_state_indices", list(range(batch))),
        ("intermediate_state_indices", list(range(batch))),
        ("cu_seqlens", list(range(0, cfg.T + 1, steps))),
    ):
        vi[name] = index_view(values, index_dtype)
    rings = index_view(list(range(batch)), index_dtype)
    written = [f"replayssm_{name}" for name in ("rawv", "rawk", "g", "beta")]
    written += [f"intermediate_conv_{name}" for name in "qkv"]
    guarded = []
    if layout == "packed_qkv":
        # Production Q/K/V share a token stride. Both convolution buffers
        # store the window before the packed channel dimension.
        tokens = torch.cat([vi["x_" + part] for part in "qkv"], dim=-2)
        for part, view in zip("qkv", tokens.chunk(3, dim=-2)):
            vi["x_" + part] = view
        for prefix in ("cs_", "intermediate_conv_"):
            windows = torch.cat([vi[prefix + part].transpose(-1, -2) for part in "qkv"], dim=-1)
            for part, view in zip("qkv", windows.chunk(3, dim=-1)):
                vi[prefix + part] = view.transpose(-1, -2)
    elif layout != "packed":
        for name in ["recurrent_state", *written]:
            kind = "inner" if layout == "inner" and name.startswith("replayssm_") else "pitched"
            # State remains legally aligned; only rings/windows use offset one.
            offset = 1 if layout == "unaligned" and name != "recurrent_state" else 8
            vi[name], storage, mask = layout_copy(vi[name], kind, offset=offset)
            guarded.append((storage, mask, storage.clone()))
    readonly = [vi[name] for name in ("recurrent_state", "cs_q", "cs_k", "cs_v")]
    before = [value.clone() for value in readonly]
    out = torch.empty_like(vi["x_v"])
    metrics = [("out", None, 6e-3)]
    metrics += [(f"ring_{name}", f"replayssm_{name}", 6e-3 if name in ("rawv", "rawk") else 5e-6)
                for name in ("rawv", "rawk", "g", "beta")]
    metrics += [(f"ic_{name}", f"intermediate_conv_{name}", 5e-6) for name in "qkv"]

    def reset():
        for name in written:
            vi[name].zero_()
        out.fill_(7)

    def invoke():
        return fused_kda_decode_mtp_dspark(**vi, out=out)

    def check(want, graph):
        bits = None
        for graph_mode in (False, True):
            if guard is not None:
                guard()
            reset()
            graph.replay() if graph_mode else invoke()
            torch.cuda.synchronize()
            for reference, name, tol in metrics:
                got = out if name is None else vi[name]
                expected = want[reference]
                assert torch.isfinite(got).all(), reference
                assert torch.count_nonzero(got[expected == 0]) == 0, "padding/spare storage changed"
                if reference == "out":
                    no_write = expected == 7
                    assert torch.all(got[no_write] == 7), "invalid index wrote output"
                    error = score(got[~no_write], expected[~no_write], reference)
                else:
                    error = score(got, expected, reference)
                assert error["finite"] and error["max_rel"] <= tol, error
                if reference.startswith("ic_"):
                    assert torch.equal(got, expected.to(got.dtype)), reference
            current = [out, *(vi[name] for name in written)]
            if bits is None:
                bits = [value.clone() for value in current]
            else:
                assert all(torch.equal(a, b) for a, b in zip(current, bits)), "verify Graph mismatch"
            assert all(torch.equal(a, b) for a, b in zip(readonly, before)), "verify mutated persistent state"
            for storage, mask, old in guarded:
                assert torch.equal(storage[~mask], old[~mask]), "verify wrote a layout hole"

    def restore_indices():
        vi["ssm_state_indices"].copy_(torch.arange(batch, device="cuda"))
        vi["intermediate_state_indices"].copy_(torch.arange(batch, device="cuda"))
        vi["cu_seqlens"].copy_(torch.arange(0, cfg.T + 1, steps, device="cuda"))
        rings.copy_(torch.arange(batch, device="cuda"))

    for mapped in (False, True):
        restore_indices()
        if mapped:
            vi["replayssm_ring_indices"] = rings
        else:
            vi.pop("replayssm_ring_indices", None)
        reset()
        invoke()
        if not mapped and (expected_split is not None or expected_symbol is not None):
            pattern = expected_symbol or rf"verify_steps_kernel<{steps}, {expected_split},"
            assert_dispatched_kernel(invoke, pattern)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            invoke()
        for rotation in (0, 1):
            slots = [(batch - i + rotation) % (batch + 2) for i in range(batch)]
            slots[-1] = -1
            vi["ssm_state_indices"].copy_(torch.tensor(slots, device="cuda"))
            vi["intermediate_state_indices"].copy_(torch.tensor(
                [(batch + 4 - i + rotation) % cfg.scratch_rows for i in range(batch)], device="cuda"))
            rings.copy_(torch.tensor([(batch + 3 - i + rotation) % cfg.ring_rows
                                     for i in range(batch)], device="cuda"))
            reset()
            check(verify_reference(vi, cfg), graph)
        if high_words:
            assert index_dtype == torch.int64 and batch >= 4 and not onorm
            probes = ["ssm_state_indices", "intermediate_state_indices", "cu_seqlens"]
            if mapped:
                probes.append("replayssm_ring_indices")
            for name in probes:
                restore_indices()
                reset()
                oracle_inputs = dict(vi)
                oracle_inputs["ssm_state_indices"] = vi["ssm_state_indices"].clone()
                blocked = (0, 1) if name == "cu_seqlens" else (1,)
                oracle_inputs["ssm_state_indices"][list(blocked)] = -1
                want = verify_reference(oracle_inputs, cfg)
                # The oracle does not truncate int64. Model padding or no-write
                # explicitly before injecting a non-sign-extended high word.
                if name != "ssm_state_indices":
                    for n in blocked:
                        want["out"][:, n * steps:(n + 1) * steps].fill_(7)
                vi[name][1] = (1 << 32) + (steps if name == "cu_seqlens" else 1)
                check(want, graph)
                print(f"SPLIT_HIGH_WORD_PASS B={batch} H={heads} mapped={mapped} index={name}")
                del want, oracle_inputs
        del graph
    print(f"SPLIT_BOUNDARY_PASS B={batch} H={heads} dtype={dtype} steps={steps} "
          f"L={ring_len} layout={layout} indices={index_dtype} norm={onorm} None/mapped dynamic Graph")



def run_m890_prepared_s16():
    # On 39-CU M890P, ring_len=16 uses prepared VS2 for heads < 60 and 78 < heads <= 192,
    # and prepared VS1 for 60 <= heads <= 78 and heads > 192. Ring length 32 keeps
    # B31/H12 on ordinary staged VS1.
    for batch, ring_len, split, mode, enum_name in (
        (1, 16, 2, 3, "kStageWindow16"),
        (5, 16, 1, 3, "kStageWindow16"),
        (16, 16, 2, 3, "kStageWindow16"),
        (21, 16, 1, 3, "kStageWindow16"),
        (31, 16, 1, 3, "kStageWindow16"),
        (31, 32, 1, 2, "kStage"),
    ):
        # Kineto may report the native Itanium symbol or its demangled spelling.
        symbol = (rf"verify_kernel<{split},\s*[^,]*(?:\){mode}|::{enum_name}),\s*false,\s*float,"
                  rf"|verify_kernelILi{split}ELNS_3OutE{mode}ELb0Ef")
        run_split_case(batch, 12, steps=16, ring_len=ring_len, layout="packed_qkv",
                       onorm=True, expected_symbol=symbol)

def run_split_boundaries(guard=None):
    for batch, heads in ((6, 32), (12, 16)):
        for layout in ("packed", "pitched", "unaligned", "inner"):
            run_split_case(batch, heads, layout=layout, high_words=layout == "packed", guard=guard)
        run_split_case(batch, heads, dtype=torch.bfloat16, guard=guard)
        run_split_case(batch, heads, index_dtype=torch.int32, guard=guard)
    for batch in (3, 7):
        run_split_case(batch, 32, guard=guard)
    for steps in (3, 5):
        run_split_case(6, 32, steps=steps, guard=guard)
    run_split_case(6, 32, ring_len=32, guard=guard)
    run_split_case(6, 32, onorm=True, guard=guard)
    run_split_case(26, 6, steps=16, onorm=True, guard=guard)


def run_bf16_glm_and_dk64_cases():
    """Verify BF16 H=64 multi-step/single-step and DK=64/DV=128 paths match FP32 exactly."""
    for heads, steps, ring_len, key_dim, onorm in (
        (64, 6, 6, 128, False),
        (64, 1, 1, 128, False),
        (4, 6, 6, 64, False),
        (4, 6, 6, 64, True),
    ):
        cfg = Cfg(bs=4, pool=8, ring_pool=8, scratch_pool=8, heads=heads,
                  key_dim=key_dim, num_spec=steps - 1, ring_len=ring_len,
                  onorm=onorm, checkpoint_dtype=torch.bfloat16)
        direct = build_verify_inputs(cfg)
        direct["ssm_state_indices"] = torch.tensor([3, 1, -1, 5], device="cuda", dtype=torch.int32)
        direct["replayssm_ring_indices"] = torch.tensor([2, 0, -1, 4], device="cuda", dtype=torch.int32)
        direct["intermediate_state_indices"] = torch.tensor([6, 3, -1, 2], device="cuda", dtype=torch.int32)
        direct["cu_seqlens"] = torch.arange(0, cfg.T + 1, steps, device="cuda", dtype=torch.int32)
        if heads == 64:
            direct["recurrent_state"], _, _ = layout_copy(direct["recurrent_state"], "pitched")
        if key_dim == 64:
            widths = [heads * key_dim, heads * key_dim, heads * 128]
            qkv = torch.cat([direct["x_" + s].flatten(2) for s in "qkv"], -1)
            for s, part in zip("qkv", qkv.split(widths, dim=-1)):
                direct["x_" + s] = part.view(1, cfg.T, heads, -1)
            for prefix in ("cs_", "intermediate_conv_"):
                pool = torch.cat([direct[prefix + s].transpose(-2, -1) for s in "qkv"], -1)
                for s, part in zip("qkv", pool.split(widths, dim=-1)):
                    direct[prefix + s] = part.transpose(-2, -1)
        out_keys = ("replayssm_rawv", "replayssm_rawk", "replayssm_g", "replayssm_beta",
                    "intermediate_conv_q", "intermediate_conv_k", "intermediate_conv_v")
        initial_out = {k: direct[k].clone() for k in out_keys}
        initial_h0 = direct["recurrent_state"].clone()
        got = fused_kda_decode_mtp_dspark(**direct)
        torch.cuda.synchronize()
        got_out = {k: direct[k].clone() for k in out_keys}
        # Reuse the same packed QKV/conv views so both dtypes hit the same kernel path.
        for k in out_keys:
            direct[k].copy_(initial_out[k])
        direct["recurrent_state"] = initial_h0.float()
        fp32_out = fused_kda_decode_mtp_dspark(**direct)
        torch.cuda.synchronize()
        assert torch.equal(got, fp32_out), f"BF16 verify mismatch H={heads} S={steps} DK={key_dim} norm={onorm}"
        for name in ("rawv", "rawk", "g", "beta"):
            key = f"replayssm_{name}"
            assert torch.equal(got_out[key], direct[key]), name
        direct["recurrent_state"] = initial_h0
        for k in out_keys:
            direct[k].copy_(initial_out[k])
        graph_out = torch.empty_like(got)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fused_kda_decode_mtp_dspark(**direct, out=graph_out)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(graph_out, fp32_out), "BF16 verify graph mismatch"
        print(f"PASS BF16 verify H={heads} S={steps} L={ring_len} DK={key_dim} norm={onorm}")


def main():
    print(gpu_banner())
    device = torch.cuda.get_device_properties(0)
    if (device.major, device.minor, device.multi_processor_count) == (8, 9, 39):
        run_m890_prepared_s16()
    if (device.major, device.minor, device.multi_processor_count) == (8, 0, 64):
        # The host caches the overrides on first use. Give each scenario a fresh process.
        for split in ("0", "2"):
            env = dict(os.environ, PLA_KDA_VERIFY_GATE="0", PLA_KDA_VERIFY_EAGER="0",
                       PLA_KDA_VERIFY_SPLIT=split)
            subprocess.run([sys.executable, __file__, "--first-wave-s4"], env=env, check=True)
    run_split_boundaries()
    run_bf16_glm_and_dk64_cases()
    for dtype in (torch.float32, torch.bfloat16):
        for steps in (*range(1, 9), 9, 16, 32):
            for onorm in (False, True):
                run_state_case(dtype, steps, onorm)
        run_state_case(dtype, 4, inner=True, ring_rows=10,
                       index_dtype=torch.int32)
    # Default policy exercises VSPLIT=2 and VSPLIT=1 respectively.
    run_case(4, 4, 4)
    run_case(32, 12, 5)
    run_case(1024, 8, 4)
    print("RESULT: all PASS")


if __name__ == "__main__":
    if sys.argv[1:] == ["--first-wave-s4"]:
        if os.environ.get("PLA_KDA_VERIFY_SPLIT") == "2":
            run_split_case(16, 4, expected_split=2)
        else:
            for batch, heads, split in ((63, 1, 4), (16, 4, 4), (18, 4, 4), (73, 1, 2)):
                run_split_case(batch, heads, expected_split=split)
            run_split_case(16, 4, ring_len=32, expected_split=2)
    else:
        main()
