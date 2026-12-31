# Dense GDN prefill on TC02

Build the `pla.prefill.flashqla` namespace with the pinned ACTLIZE submodule.
Check `pla.prefill.flashqla.HAS_TC02_GDN64` and the TC02 device capability
before dispatch. The entry point accepts one complete sequence at a time.
The caller supplies contiguous normalized BF16 Q and K of shape
`[1,T,32,64]`, contiguous BF16 V of shape `[1,T,128,64]`, and FP32
log-decay and activated beta tensors of shape `[1,T,128]`. Each consecutive
group of four V heads uses one Q/K head. Pass the log of the decay factor
itself. The kernel performs the prefix sum.

```python
from pla.prefill.flashqla import chunk_gated_delta_rule_fwd

state = None
for q, k, v, g, beta, cu in chunks:
    _, _, out, _, state = chunk_gated_delta_rule_fwd(
        q, k, v, g, beta, scale=0.125, initial_state=state,
        cu_seqlens=cu, is_inference=False, output_final_state=True,
        normalize_qk=False, auto_cp=False,
    )
    consume(out)
```

Use `scale=1.0` if Q already contains the factor 1/8. The initial state is
read-only. The returned FP32 state has shape `[1,128,64,64]` in **K,V**
order. Transpose and make contiguous at the boundary for a V,K state pool.
Use `cu_seqlens=[0,T]` as a device int32 tensor. The optional host mirror
`raw_cu_seqlens=(0,T)` avoids a device read for unversioned inference
tensors. Keep that mirror consistent with the device tensor.

The default path for complete 32-row tiles at T >= 64 precomputes the two
folded coefficients and decay, requiring 196 extra bytes per token per V
head. Set `PLA_FLASHQLA_TC02_FOLDED=0` to use the lower-memory fused path.
It also handles partial tiles. Both paths keep recurrent state in FP32
and round intermediate matrix operands to BF16 on regular heads. Within each tile,
a run of three rows with absolute key dot product above 0.97 against any
of the preceding four rows selects FP32 for the affected Q/K head and
its four V heads for the entire call. This heuristic addresses repeated
keys and short periods. It cannot certify accuracy for arbitrary inputs.

The KKT kernel marks heads on device. Each marked head skips the regular
forward and uses a 16-row triangular solve and FP32 matrix products. The
four V heads share the Gram and causal QK tiles. The folded forward runs
both kinds of heads in one grid and reuses the marked heads' coefficient
storage. The non-folded path reserves up to 17 MiB of temporary storage
for 1024 rows, plus 2 MiB for state when T > 1024 and the caller does not
request it. Those buffers are allocated even when no head is marked.
The public gate prefix sums and ungated A still use the original 32-row
tiles. The D64 solves accumulate each dot product in ascending column
order. Two warps share a Gram tile and a QK tile. Each half-warp forms
both gated matrices for one V head using the same decay product.
The two coefficient kernels and the folded forward map grid slots to
keys with a warp ballot and a prefix population count. This keeps the
work grouped even for scattered marks. It does not change the order of
the returned heads. Each warp reads all 32 flags after KKT completes.

The folded forward prefetches two consecutive 16-row tiles at once.
The FP32 coefficients share a 128-byte row with even and odd columns
packed separately within each group of eight. The swizzled 16-bit loads
move both halves of each FP32 bit pattern without rounding. K is read in
both orientations from one shared tile. The recurrence still advances
in 16-row steps, with four independent FP32 increments merged into the
carried state by a final FMA per element. Keep this FMA separate from
the matrix products to limit drift on long sequences without decay.
The non-folded path stages one tile at a time to respect window bounds.

Run from a checkout matching the installed binary.

```bash
python3 -m pytest -q tests/test_gdn_prefill_tc02_d64.py
python3 tests/test_gdn_prefill_tc02_d64.py --long
python3 scripts/prefill/flashqla/e2e_acc_full.py
python3 scripts/prefill/flashqla/bench_gdn64.py --pairs 8 --repeat 32 --fla repo --json paired.json
python3 scripts/prefill/flashqla/bench_gdn64_repair.py --baseline old.whl --candidate new.whl --mode all --pairs 8 --repeat 6 --json repair.json
acu --profile-from-start no --cache-control none --metrics ppu__time_duration.sum,dram__bytes.sum,dram__bytes_read.sum,dram__bytes_write.sum -o d64_4096 python3 scripts/prefill/flashqla/bench_gdn64.py --trace-only pla64 --profile-range --lengths 4096 --warmup 3
```

Use `--trace-only pla128` for the D128 control. The benchmark matches the
sum of Q/K and V channels and compares operator medians with profiling off.
Physical HBM bandwidth is the sum of the DRAM byte counters divided by the
sum of kernel durations in ns. Include every kernel in the measured range,
and check the actual byte totals before pairing different lengths.

The repair benchmark alternates two native extensions on the same
inputs. It varies the number of marked Q/K heads for repeated keys,
near-collinear keys and a short run confined to one tile. It checks
unmarked heads and both public auxiliary tensors for exact equality.
Add `--require-exact` to check all output and state values against the
previous tiled FP32 implementation. Use the independent sequential FP32
tests above to check accuracy.
