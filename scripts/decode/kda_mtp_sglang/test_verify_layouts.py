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


def main():
    print(gpu_banner())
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
    main()
