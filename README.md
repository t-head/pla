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

### M890P GDN four-token verification

On 39-CU M890P devices, the k-last SGLang entry can verify four BF16 draft
tokens per request with in-kernel Q/K normalization and FP32 state. The fast
path requires a linear chain, `disable_state_update=True`, and contiguous
state and checkpoint pools. It supports 2, 4, 8 or 16 local Q/K heads with
2, 3 or 8 value heads per Q/K head. Both head dimensions are 128.

For a batch of B requests, allocate space for 4 × B packed tokens and pass
contiguous int32 offsets of length B + 1. Each request may contain zero
through four active tokens. Pass B live indices and at least B scratch indices
as contiguous int32 vectors. Only the first B scratch indices are used.
Requests can share live state. Give each active writer a unique scratch slot
in a separate buffer shaped `[slots, steps, HV, 128, 128]` with at least four
steps. The caller commits the accepted prefix. Tree verification and vLLM
slot tables keep their existing dispatch.

### M890P GDN long prefill

The standard `pla.prefill.flashqla` build includes folded prefill kernels for
39-CU M890P devices with BF16 inputs, head dimension 128 and indexed FP32
state. Single-sequence inference with 16 Q/K heads and 32 value heads can
also start from zero without a pool when Q/K normalization is enabled and
the pre-activated input has 1,024 to 32,768 tokens.

Packed raw gating uses folded prefill for eligible unpadded layouts with
automatic context parallelism enabled. The dispatch policy in
[`tc02_folded_policy.py`](pla/prefill/flashqla/private/tc02_folded_policy.py)
uses head counts and sequence lengths. The FP64 repair guard uses FP32
sigmoid values. The folded scan keeps state updates in token space until
the final multiplication by the original keys. This avoids rounding a
key-weighted matrix to BF16, which can introduce state drift when keys are
correlated and decay is weak. The scan splits coefficients, residuals and
token updates into high and low BF16 parts and accumulates first-order
corrections in FP32. Inference omits the unused inverse. Calls with
`is_inference=False` still return it. The recurrent state stays in FP32.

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
