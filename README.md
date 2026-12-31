# PLA

## Overview

PLA provides high-performance PyTorch extensions for linear-attention decode and
prefill workloads on T-Head PPU. It includes optimized kernels for Gated Delta
Networks (GDN) and Kimi Delta Attention (KDA), targeting the `ppu001` and
`ppu0015` architectures.

## Features

- GDN and KDA decode kernels with k-last, v-last, packed, and MTP paths.
- FlashQLA GDN prefill and FlashKDAPro KDA prefill kernels.
- Dedicated PyTorch namespaces that can be built independently.
- CUDA Graph-compatible execution paths and optional runtime diagnostics.
- Device-specific decode auto-tuning and production lookup tables.
- Integrations validated with SGLang and vLLM workloads.

## Release Notes

### v1.0.0-Initial Public Release

The first public release of PLA includes the production PPU kernels, Python
interfaces, build tooling, validation scripts, and tuned decode configurations.
See [CHANGELOG.md](CHANGELOG.md) for details.

## Quick Start

### Requirements

- T-Head PPU with `ppu001` or `ppu0015` support
- PPU SDK
- Python and PyTorch
- [ACTLIZE](https://github.com/t-head/actlize) v1.0.0 for prefill kernels

Set `PPU_SDK_DIR` if the SDK is not installed at `/usr/local/PPU_SDK`. Set
`PPU_ACTLIZE_DIR` to use an ACTLIZE checkout outside `3rdparty/actlize`.

### Build and Install

```bash
git clone --recursive https://github.com/t-head/pla.git
cd pla

# Build all production namespaces.
python scripts/build.py --mode tuned

# Install the package.
pip install . --no-build-isolation
```

Build a single namespace when only one kernel family is required:

```bash
python scripts/build.py --namespace pla.decode
python scripts/build.py --namespace pla.decode.gdn.v_last
python scripts/build.py --namespace pla.decode.kda_replayssm_sglang
python scripts/build.py --namespace pla.decode.kda_replayssm_vllm
python scripts/build.py --namespace pla.prefill.flashqla
python scripts/build.py --namespace pla.prefill.flashkdapro
```

## Interfaces

| Namespace | Capability |
|---|---|
| `pla.decode` | k-last GDN/KDA decode, packed decode, and KDA compatibility APIs |
| `pla.decode.gdn.v_last` | v-last GDN decode |
| `pla.decode.gdn_replayssm` | Common GDN replay decode, verify, and materialize APIs |
| `pla.decode.gdn_replayssm_sglang` | SGLang GDN verify, cursor advance, and accepted-prefix commit |
| `pla.decode.gdn_replayssm_hlm` | TensorRT-LLM-compatible cached GDN replay and layered commit |
| `pla.decode.kda_replayssm_sglang` | SGLang KDA ReplaySSM verification and state commit |
| `pla.decode.kda_mtp_sglang` | Compatibility API and build selector for SGLang ReplaySSM |
| `pla.decode.kda_replayssm_vllm` | Paged KDA ReplaySSM verify and accepted-prefix commit for vLLM |
| `pla.prefill.flashqla` | FlashQLA GDN prefill and packed-QKV GDN prefill |
| `pla.prefill.flashkdapro` | FlashKDAPro KDA prefill |

For API signatures, tensor contracts, environment variables, and detailed usage,
see the [PLA API Reference](docs/readme.md). Prefill implementation details are
available in the [prefill guide](docs/prefill_readme.md).

### M890P GDN long prefill

The standard `pla.prefill.flashqla` build includes folded prefill kernels for
39-CU M890P devices with BF16 inputs, head dimension 128, and an indexed FP32
state pool. Pre-activated inputs use the tc02 length thresholds and measured
layout overrides. Packed raw inputs use folded prefill for measured, unpadded
layouts with auto-CP enabled. Dispatch uses the value heads, Q/K heads,
and complete sequence offsets.

For packed raw inference with indexed FP32 state, the 8:1 grouped-value
path covers 8 value heads and 1 Q/K head with 1–5 requests, or 16 value
heads and 2 Q/K heads with 1–3 requests. It requires 128–32768 tokens in
total and at least 96 per request. CP uses FP32 transition matrices to
preserve small decays between segments while retaining the standard folded
coefficient kernel. Set `PLA_FLASHQLA_TC02_FOLDED=0` to disable folded
prefill on this device.

Packed raw keeps the established FP32 sigmoid for the FP64 repair guard.
Other packed layouts use the established dispatch, including the calibrated
single-sequence 8K CP kernels for 6 and 12 value heads. Folded prefill uses
FP32 coefficient preparation and CP transitions for long weak-decay
recurrences. CP retains the full prefix history across segments.

### TC02 KDA Mega Fusion decode with DK=64 and DV=128

`pla.decode.kda.fused_kda_decode_mega_forward` consumes one token per
request. Pack all Q heads, all K heads and all V heads in that order into
`x[B,256*H]`. Q, K and the raw decay gate have 64 channels per head.
V, the output gate and the output have 128. Use `dt_bias[H,64]`,
`raw_g[B,H,64]`, `raw_beta[B,H]` and an FP32 state pool of shape
`[slots,H,128,64]`. Both raw gates also accept a leading singleton axis.
The output shape is `[1,B,H,128]`. Activations may be BF16 or FP16.

For separate projections, omit `x` and pass `x_qk=` and `x_v=` by keyword
to the same function. Use `[B,2*H*64]` (all Q heads followed by all K heads)
and `[B,H*128]` with the same device and activation dtype. Each input must
have unit channel stride and a row stride at least its width. The two row
strides can differ. Column slices are read directly without concatenation.
Check `pla.decode.kda.KDA_MEGA_SUPPORTS_TC02_DK64_SPLIT` for availability.
Weights, bias and convolution history retain their packed Q|K|V layout.

Convert FP32 convolution weights once with
`weight.reshape(256 * H, 4).T.contiguous()`. The convolution history
uses `[slots,256*H,3]` with channel stride 1 and tap stride `256*H`.
Use distinct slots for active requests. Negative IDs and indices outside
either pool yield zero output and leave both pools untouched. Diagnostics
can reject invalid IDs before launch. Supply both `output_gate` and
`norm_weight` to fuse gated RMSNorm. The optional `KDA_DECODE_IMPL=ref`
supports DK128 only. See `tests/test_kda_decode_mega.py` for regression cases.

### TC02 KDA verification with DK64 and DV128

Use `pla.decode.kda.fused_recurrent_kda` with packed Q, K and raw decay
`[1,T,H,64]`, V and output `[1,T,H,128]`, and raw beta `[1,T,H]`.
Use one activation dtype (BF16 or FP16) and FP32 `A_log`, `dt_bias` and
state `[slots,H,128,64]`. The state pool can have padding between slots.

For vLLM, `cu_seqlens[N+1]` selects the active prefix of the slot table.
Each request reads its accepted state and writes one state per draft token.
Active requests must own disjoint slots. Four-column tables with at most
65,535 active requests select the Verify-4 kernel for any local head count,
with or without a gate lower bound. Other layouts use the general kernel.
Check `pla.decode.kda.KDA_VERIFY_SUPPORTS_TC02_DK64` for API support.

For `pla.decode.fused_sigmoid_gating_delta_rule_forward_k_last` with linear vLLM
slot tables (`is_sglang=False`, 2D `initial_state_indices`), BF16 activations,
an FP32 state pool, FP32 `dt_bias`/`A_log`, a lower bound and QK L2 norm, chains
of at most 16 steps default on TC02 to the register-resident `warp` verify
kernel (single-warp prologue and coalesced state transfers, preserving the
four-lane recurrent reduction). Other layouts keep the general `kda_chain64`
kernel. Set `PLA_KDA_CHAIN64_VLLM_IMPL=fast` for the previous schedule or
`PLA_KDA_CHAIN64_VLLM_IMPL=chain64` (`0` or `ref`) to force the general kernel.
See `tests/test_kda_chain64_vllm.py` and
`scripts/decode/bench_kda_chain64_vllm.py`.

Bitwise checks compare `warp` with `fast` on the tested inputs. Both normalize
K before the recurrence, so FP32 rounding can differ from `chain64`. Against
`chain64`, the benchmark checks BF16 outputs at rtol=2e-2, atol=2e-4 and FP32
state at rtol=1e-5, atol=2e-6. The default `warp` schedule also supports dense
input without `cu_seqlens`. Invalid intervals and positive out-of-bounds slots
trap as in `chain64`. Empty requests consume no slots.

For SGLang, linear verify with the same K-last API also defaults on TC02 to the
register-resident verify kernel (eight-lane reduction with a different FP32
summation order). It requires one int32 source index per request, disabled state
updates, a separate FP32 scratch pool and its int32 indices. Only the active
prefix of a longer scratch index vector is read. Slot zero is valid. A negative
source masks the request and a negative scratch index suppresses snapshots. Set
`PLA_KDA_CHAIN64_SGLANG_IMPL=chain64` (`0` or `ref`) to force the general
kernel. Set either switch **before** CUDA Graph capture. This does not route
tree verification, ReplaySSM or fused convolution through the K-last API.

### KDA prefill state precision

TC02 KDA prefill retains an FP32 master state. BF16 inputs and BF16 MMA operands
remain supported, and external initial/final state may use BF16 or FP32 storage.
External state dtype does not select internal residency.

Set `PLA_FLASHKDA_TC02_INVERSE_REPAIR=1` to enable finite inverse-conditioning
repair in ordinary TC02 KDA prefill. This check is off by default to avoid
routing an entire head through FP32 repair when a finite tile exceeds the
conditioning thresholds. Nonfinite inverses and the other independent repair
triggers keep their existing protection.

Set `PLA_FLASHKDA_TC02_PREFIX_REPAIR=1` to enable FP32 initial-state prefix
projection repair in ordinary TC02 KDA prefill. This check is also off by default;
the regular BF16 projection operands can discard small FP32 cancellation
residuals. Enable it when that stronger projection accuracy is required. The
corresponding strict prefix regression cases run only when this variable is `1`.

Checkpoint tracking keeps both checks enabled. Set either variable before
capturing a CUDA Graph; existing Graph replays retain their capture-time settings.

### vLLM KDA ReplaySSM

`kda_replay_verify` reads paged checkpoints, returns BF16 attention output,
and writes per-request replay records. The commit context replays accepted
prefixes into FP32 checkpoint state and updates the convolution history.
The API uses head dimension 128 and supports speculative windows of 1 to 32
tokens.

Allocate each layer's records with
`KDAReplayRecords.allocate(max_num_reqs, num_heads, spec_query_len, device)`.
Pass these records to verify and expose them as `layer.replay_records` alongside
`layer.kv_cache = (conv_state, checkpoint_state)`. Create the commit context
before CUDA Graph capture and keep the cache and record tensors in place for
its lifetime. Layers can share a storage allocation when their writable cache
regions are disjoint.

The following commit uses the same projection capacity and query metadata as
verify.

```python
from pla.decode.kda_replayssm_vllm import KDAReplayCommitContext

ctx = KDAReplayCommitContext.create(
    layers, spec_query_len, max_num_reqs, conv_state_layout=conv_state_layout
)

# After verify fills the records and sampling produces num_sampled.
plan = ctx.commit(
    num_sampled,
    state_indices,
    query_start_loc,
    token_capacity=mixed_qkv.shape[0],
)
```

The context reuses plan buffers. Order its commits, plan reads, and graph replays
on the same stream or with stream events. A later commit or replay overwrites
the plan. Use separate contexts and nonconflicting cache accesses for concurrent
execution.

Default replay uses FP32 arithmetic. Set `PLA_KDA_NATIVE_FP64_REPAIR=1` at
build time to enable diagnostic repair. See the
[vLLM ReplaySSM API](pla/decode/kda_replayssm_vllm/__init__.py) for the full
verify signature and optional commit alignment arguments.

## Validation

Run tests against the installed package on an idle PPU:

```bash
PLA_SANITY_CHECK=1 python -m pytest -q tests/test_sanity_check.py
python scripts/decode/test_fused_sigmoid_gating_recurrent_k_last.py
python tests/test_kda_replayssm_vllm.py --phase=functional
python scripts/prefill/flashqla/e2e_acc_full.py
python scripts/prefill/flashkdapro/e2e_acc_full.py
```

## License

PLA is released under the [BSD 3-Clause License](LICENSE). Third-party software
and attribution information are listed in [NOTICE](NOTICE) and `LICENSES/`.
