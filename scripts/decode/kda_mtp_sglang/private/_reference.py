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

"""fp64 reference implementations -- the correctness oracle for the H20 port.

Both references were derived by reading the kernels line by line, not from a
paper, so the op order matches the kernels' intent exactly. Everything runs in
float64 so the fp32 kernels can be scored against a materially more accurate
answer instead of against each other.

Layout note that trips people up: the fold kernel's `b_h` tile is [BK, BV]
(K rows, V cols) while `temporal` is [..., HV, V, K]. Element (k, v) of the tile
lives at offset v*K + k, i.e. b_h[k, v] == temporal[hv, v, k]. Both references
below carry the state as [V, K] to match `temporal`, and the gate therefore
broadcasts along K.

The shared recurrence, per head, per token:

    h[v, k] *= exp(gk[k])                 # per-K log-decay
    shk[v]   = sum_k h[v, k] * k[k]
    vn[v]    = (v[v] - shk[v]) * beta
    h[v, k] += vn[v] * k[k]               # rank-1 update
    o[v]     = sum_k h[v, k] * q[k]       # read AFTER the update
"""

import math

import torch

HEAD_DIM = 128
CONV_W = 4
CONV_WIN = CONV_W - 1
L2_EPS = 1e-6


def _silu(x):
    return x * torch.sigmoid(x)


def _causal_conv_silu(x_seq, cs, w):
    """Width-4 causal conv + silu over [cs(3) || x], per channel.

    x_seq [T, C] / cs [C, 3] / w [C, 4]  ->  ([T, C] post-silu,
                                              [T, C, 3] post-advance windows)

    The kernel keeps a 3-slot sliding register window seeded from the conv
    state, folds in x_t with the last tap, then shifts. Window snapshot for
    step t is the window AFTER consuming x_t, which is what the conv rollback
    restores.
    """
    T, C = x_seq.shape
    full = torch.cat([cs.transpose(0, 1), x_seq], dim=0)     # [3 + T, C]
    out = torch.empty(T, C, dtype=x_seq.dtype, device=x_seq.device)
    win = torch.empty(T, C, CONV_WIN, dtype=x_seq.dtype, device=x_seq.device)
    for t in range(T):
        acc = torch.zeros(C, dtype=x_seq.dtype, device=x_seq.device)
        for j in range(CONV_W):
            acc = acc + full[t + j] * w[:, j]
        out[t] = _silu(acc)
        for j in range(CONV_WIN):
            win[t, :, j] = full[t + 1 + j]
    return out, win


def verify_reference(vi: dict, cfg, dtype=torch.float64) -> dict:
    """Recompute fused_kda_decode_mtp_dspark in fp64.

    Returns the output plus the four ring records and the conv-window snapshots,
    so a single call scores every side effect the kernel is contracted to make.
    """
    dev = vi["x_q"].device
    H, T = cfg.heads, cfg.T
    dtn, L = cfg.draft_token_num, cfg.ring_len
    f64 = dict(dtype=dtype, device=dev)

    x_q = vi["x_q"][0].to(dtype)          # [T, H, D]
    x_k = vi["x_k"][0].to(dtype)
    x_v = vi["x_v"][0].to(dtype)
    g_raw = vi["g"][0].to(dtype)          # [T, H, D]
    b_raw = vi["beta"][0].to(dtype)       # [T, H]
    A_log = vi["A_log"].to(dtype)         # [H]
    dt_bias = vi["dt_bias"].to(dtype)     # [H*D]
    scale = float(vi["scale"])
    lower_bound = float(vi["lower_bound"])
    cu = vi["cu_seqlens"].tolist()
    slots = vi["ssm_state_indices"].tolist()
    scratch = vi["intermediate_state_indices"].tolist()

    ring_indices = vi.get("replayssm_ring_indices")
    rows = slots if ring_indices is None else ring_indices.tolist()
    out = torch.zeros(1, T, H, HEAD_DIM, **f64)

    def snapshot(name, shape):
        value = vi.get(name)
        return value.to(dtype).clone() if value is not None else torch.zeros(shape, **f64)

    ring_shape = (cfg.slots, H, L, HEAD_DIM)
    window_shape = (cfg.slots, dtn, H * HEAD_DIM, CONV_WIN)
    ring_rawv = snapshot("replayssm_rawv", ring_shape)
    key_shape = (cfg.slots, H, L, x_k.size(-1))
    ring_rawk = snapshot("replayssm_rawk", key_shape)
    ring_gk = snapshot("replayssm_g", key_shape)
    ring_beta = snapshot("replayssm_beta", (cfg.slots, H, L))
    key_window = (cfg.slots, dtn, H * x_k.size(-1), CONV_WIN)
    ic_q = snapshot("intermediate_conv_q", key_window)
    ic_k = snapshot("intermediate_conv_k", key_window)
    ic_v = snapshot("intermediate_conv_v", window_shape)

    for n in range(cfg.bs):
        slot, srow, ring = slots[n], scratch[n], rows[n]
        if slot < 0:
            continue
        bos, eos = cu[n], cu[n + 1]
        n_tok = eos - bos
        for h in range(H):
            sl = slice(h * x_k.size(-1), (h + 1) * x_k.size(-1))
            sv = slice(h * x_v.size(-1), (h + 1) * x_v.size(-1))
            wq = vi["w_q"][sl].to(dtype)
            wk = vi["w_k"][sl].to(dtype)
            wv = vi["w_v"][sv].to(dtype)
            csq = vi["cs_q"][slot, sl].to(dtype)
            csk = vi["cs_k"][slot, sl].to(dtype)
            csv = vi["cs_v"][slot, sv].to(dtype)

            q_c, q_w = _causal_conv_silu(x_q[bos:eos, h], csq, wq)
            k_c, k_w = _causal_conv_silu(x_k[bos:eos, h], csk, wk)
            v_c, v_w = _causal_conv_silu(x_v[bos:eos, h], csv, wv)

            ic_q[srow, :n_tok, sl] = q_w
            ic_k[srow, :n_tok, sl] = k_w
            ic_v[srow, :n_tok, sv] = v_w
            ring_rawk[ring, h, :n_tok] = k_c      # post-conv, PRE-L2norm
            ring_rawv[ring, h, :n_tok] = v_c

            # q/k L2 norm; q additionally folds in `scale`
            q_n = q_c / torch.sqrt((q_c * q_c).sum(-1, keepdim=True) + L2_EPS) * scale
            k_n = k_c / torch.sqrt((k_c * k_c).sum(-1, keepdim=True) + L2_EPS)

            beta = torch.sigmoid(b_raw[bos:eos, h])
            ring_beta[ring, h, :n_tok] = beta

            exp_A = torch.exp(A_log[h])
            gk = lower_bound * torch.sigmoid(exp_A * (g_raw[bos:eos, h] + dt_bias[sl]))
            ring_gk[ring, h, :n_tok] = gk
            decay = torch.exp(gk)                                # [T, D]

            hs = vi["recurrent_state"][slot, h].to(dtype)  # [V, K]
            for t in range(n_tok):
                hs = hs * decay[t][None, :]
                shk = (hs * k_n[t][None, :]).sum(-1)             # [V]
                vn = (v_c[t] - shk) * beta[t]
                hs = hs + vn[:, None] * k_n[t][None, :]
                out[0, bos + t, h] = (hs * q_n[t][None, :]).sum(-1)

    if vi.get("onorm_gate") is not None:
        gate = torch.sigmoid(vi["onorm_gate"][0].to(dtype))
        w = vi["onorm_weight"].to(dtype)
        eps = float(vi["onorm_eps"])
        rms = torch.rsqrt((out[0] * out[0]).mean(-1, keepdim=True) + eps)
        out = (out[0] * rms * w[None, None, :] * gate).unsqueeze(0)

    return dict(out=out, ring_rawv=ring_rawv, ring_rawk=ring_rawk,
                ring_g=ring_gk, ring_beta=ring_beta,
                ic_q=ic_q, ic_k=ic_k, ic_v=ic_v)


def fold_reference(ci: dict, cfg, dtype=torch.float64, track_idx=None,
                   track_step=None, null_block_id=-1) -> torch.Tensor:
    """Recompute the exact-fold (commit) in fp64. Returns the folded `temporal`.

    Mirrors kda_replayssm_exact_fold_kernel: division-form L2 norm with eps
    inside the sqrt, per-K gate decay, then decay -> delta -> rank-1.
    """
    initial = ci["temporal"].to(dtype).clone()
    temporal = initial.clone()
    rawv, rawk = ci["rawv"].to(dtype), ci["rawk"].to(dtype)
    gkc, betac = ci["gk"].to(dtype), ci["beta"].to(dtype)
    idx = ci["state_batch_indices"].tolist()
    rings = ci.get("ring_indices")
    rows = idx if rings is None else rings.tolist()
    acc = ci["accept_lens"].tolist()
    tracks = track_idx.tolist() if track_idx is not None else []
    steps = track_step.tolist() if track_step is not None else []
    nl, _, HV = temporal.shape[0], temporal.shape[1], temporal.shape[2]
    H = rawk.shape[2]
    grp = HV // H                                  # v-heads per k-head

    for l in range(nl):
        for n, slot in enumerate(idx):
            ring = rows[n]
            if slot <= null_block_id or acc[n] <= 0 or ring < 0:
                continue
            if not (0 <= slot < temporal.shape[1] and ring < rawv.shape[1] and
                    acc[n] <= rawv.shape[3]):
                continue
            for hv in range(HV):
                h = hv // grp
                hs = initial[l, slot, hv]         # [V, K]
                for t in range(acc[n]):
                    kk = rawk[l, ring, h, t]
                    vv = rawv[l, ring, hv, t].clone()
                    gg = gkc[l, ring, hv, t]
                    bb = betac[l, ring, hv, t]
                    kk = kk / torch.sqrt((kk * kk).sum() + L2_EPS)
                    hs = hs * torch.exp(gg)[None, :]
                    vv = vv - (hs * kk[None, :]).sum(-1)
                    vv = vv * bb
                    hs = hs + vv[:, None] * kk[None, :]
                    if (tracks and steps[n] == t and tracks[n] > null_block_id and
                            0 <= tracks[n] < temporal.shape[1]):
                        temporal[l, tracks[n], hv] = hs
                temporal[l, slot, hv] = hs
    return temporal


def score(got: torch.Tensor, want: torch.Tensor, name: str) -> dict:
    """Relative-error report against the fp64 oracle."""
    g, w = got.double(), want.double()
    denom = w.abs().max().clamp_min(1e-30)
    abs_err = (g - w).abs()
    rel_l2 = ((g - w).norm() / w.norm().clamp_min(1e-30)).item()
    return dict(name=name, max_abs=abs_err.max().item(),
                max_rel=(abs_err.max() / denom).item(), rel_l2=rel_l2,
                finite=bool(torch.isfinite(g).all()))


def fmt(s: dict) -> str:
    return (f"{s['name']:<22} max_abs={s['max_abs']:.3e}  "
            f"max_rel={s['max_rel']:.3e}  rel_l2={s['rel_l2']:.3e}  "
            f"finite={s['finite']}")
