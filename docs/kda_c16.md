# TC02 C16 validation

The private PpuKDA recipe at commit `68c87165` generated the starting kernels
from PLA `9ddc63d9`. The integrated translation unit uses its own device
namespaces and the public extension's checked, call-local descriptor. Source
and license notices are in `src/prefill/flashkdapro/tc02/c16` and
`LICENSES/FlashKDA-C16.txt`.

## Execution

The producer handles independent 16-token chunks. The consumer retains an
FP32 master across chunks and scans disjoint 32- or 64-row slices of the value
dimension. Contiguous and indexed FP32 states use the same kernels. A warp
builds the ragged prefix on the current stream. Device offsets and state
indices remain live across graph replay. As in the public API, each sequence
must own its destination slot. The adapter reuses the existing workspace and
padded-tail initialization. Requests of one to three tokens inside a batch
consume the producer's cached repair tokens. Explicit inverse and prefix
repair settings preserve the established implementation and its controls.

## Local repair and verified windows

Leave `PLA_FLASHKDA_TC02_C16` unset for automatic dispatch on eligible
indexed FP32 pools on 39-CU TC02. Eligibility is checked after layout
staging. Explicit `1` also admits eligible compact FP32 state pairs.
Set `0` to restore the previous dispatch. Recapture any existing graphs.
Explicit scheduling and repair options retain their previous paths.
The producer marks mandatory repairs in bit 0 of the tile's condition word.
This includes updates whose weight saturates to one. A weight at or below
FP32 unit roundoff also triggers repair if every first-row decay factor
is at most one half. The sigmoid can still return nonzero subnormals in
that range. A near-zero update alone does not force passive tiles into a
different recurrence.
The consumer reconstructs normalized inputs for those tiles and applies
the recurrence to its live FP32 master, except for the standalone path
below. Incomplete transforms are never consumed as valid factors.

On multi-request grids with device offsets, more than 39 value-slice
jobs at two slices per head and sufficient work for the existing two-pass
MMA policy, the stream also counts mandatory tiles per sequence and head.
Sparse exceptions retain PLA's standalone FP64 recurrence. Empty requests
use the same kernel's identity copy. The C16 scan, parallel windows and
verifier skip exactly those heads, so in-place repair reads original data.
The additional count tensor holds one int32 per sequence and head.

BF16 projection can lose a small difference between persistent FP32 values.
Bit 2 marks tiles where any prefix retains more than half of the incoming
state in at least one channel. Gate factors are at most one, so the first
row gives the largest prefix product. Looking only at the final product
could allow a later strong gate to erase protection for an earlier query.
If the same sequence and head has a mandatory repair and remains on the
C16 path, these tiles also use local repair. The producer
warp consults the entire head on demand, including tiles in other windows
and on either side of the current tile. This guard is a numerical heuristic.
It does not guarantee FP64 equivalence of arbitrary BF16 projections.

For small grids, `c16_parts` budgets parallel windows using only the static
token, head and sequence counts. Scratch holds two FP32 matrices per head
and window, with a maximum of 512 pairs (64 MiB). Actual window bounds
depend on the live sequence offsets. Empty and short sequences retain their
dedicated paths. The first window starts at the true input state. Later
windows replay four overlapping C16 tiles from zero to propose a carry
and suppress output writes in the overlap.

On the same stream a verifier compares each proposed FP32 carry bit for
bit with the preceding window's end state. Equality at every cut establishes
equivalence to an unsplit scan by induction for that value slice. Otherwise
the verifier recomputes the full slice from the original input. For split
sequences all final-state stores to user buffers are deferred until this
step, so in-place indexed pools are safe. This check covers segmentation,
independently of the accuracy of the underlying C16 arithmetic. Weak decay
can make replay expensive. The policy excludes larger grids that already
provide enough independent work.

## Verification on a 39-CU TC02

Build the flashkdapro namespace and run from outside the checkout with the
installed package first on the Python path. Point `ROOT` to the source tree.
Use one idle device and an environment without competing dispatch overrides.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PLA_FLASHKDA_REF_THREADS=1
unset PLA_FLASHKDA_TC02_C16
python -m pytest -rs "$ROOT/tests/test_kda_prefill_tc02.py" \
    "$ROOT/tests/test_c16_carry_edges.py" \
    "$ROOT/tests/test_c16_sparse_pool.py" \
    "$ROOT/tests/test_kimi_k3_real_gate_prefill.py"
PLA_FLASHKDA_TC02_INVERSE_REPAIR=1 PLA_FLASHKDA_TC02_PREFIX_REPAIR=1 \
    python -m pytest -rs "$ROOT/tests/test_kda_prefill_tc02.py" \
    -k 'inverse_conditioning_guard or orthogonal_prefix_preserves_fp32_state_projection'
python "$ROOT/tests/test_kda_prefill_flashkdapro.py" --phase all --tp 1,2,4,8,16,32
bash "$ROOT/scripts/prefill/flashkdapro/private/run_all_prefill_uts.sh"
for check in indexed_state_pool int32_cu_seqlens cp_plan_cache cp_correctness
do
    python "$ROOT/scripts/prefill/flashkdapro/private/test_$check.py"
done
python "$ROOT/scripts/prefill/generalized_prefill_replay.py" \
    --list-dir "$ROOT/caselist/prefill" --family kda --mode accuracy \
    --reference serial --kda-indexed-state --kda-trusted-host-offsets \
    --expected-list-files 11 --expected-records 14448 --output kda.jsonl
```

The independent FP64 tests include indexed mutable graphs, empty slots, tiny
requests and a switch between the C16 and prefix-repair paths. The window
tests change sequence boundaries, pool indices and decay on graph replay.
The projection tests place the only saturated tile before and after a
cancelling query, with both split and unsplit inputs. A graph replay also
changes the next token's decay and checks that the earlier result stays
identical while the final state reflects the new gate. The sparse-pool
test moves the FP64 work between heads and slots on one live graph. It
compares the repaired slices bit for bit with the previous dispatch,
including replays with empty or two-token neighbors. The list sweep
uses the same build's serial path as a differential check. The public tests
also exercise fallback paths. A successful test count alone gives no measure
of C16 coverage.

## Isolated A/B measurement

This compact-state microbenchmark requires the explicit switch. Use
the indexed list sweep above to check the default serving dispatch.
Set `BASE` and `CAND` to two isolated Python installation directories.
Use the same idle device and host runtime for both runs.

```bash
bench="$ROOT/scripts/prefill/flashkdapro/private/bench_tc02_c16.py"
PYTHONPATH="$BASE" PLA_FLASHKDA_TC02_C16=0 python "$bench" \
    --official --label pla120 --seed 42 --output base.json
PYTHONPATH="$CAND" PLA_FLASHKDA_TC02_C16=1 python "$bench" \
    --official --label c16 --seed 42 --output c16.json --baseline base.json --require-c16
```

The benchmark stores device event timings, raw trials, binary hashes and
sampled output/state errors. Capture and eager launches must hit C16 when
required. Evaluate real prompt latency separately with the same loaded
checkpoint, identical request tokens, no prefix reuse and matched generation
settings. Confirm the runtime actually calls FlashKDAPro and count launches
per rank before considering any promotion.
