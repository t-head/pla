/*
 * Copyright (c) 2022-2026 T-Head (Shanghai) Semiconductor Co., Ltd.
 * All rights reserved.
 *
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice, this
 * list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

/*
 * FlashKDApro PPU1.5 CuTe port — PyTorch extension binding.
 *
 * flashkdapro = flashkda + the affine-K1 / DK-split-dedicated-leader / split-V-O
 * optimizations. Exposes flashkda_fwd (full forward) and flashkda_prepare (K1).
 *
 * flashkda_fwd always runs Kernel1 (prepare) then Kernel2 (recurrence). The
 * per-shape dispatch to the "better-case-range" fast paths (register-resident
 * nows recurrence, DK/DV split, dedicated-leader) is decided inside
 * launch_flashkda_recurrence (see kernels/kernel2_recurrence.cu); the host does
 * not branch on shape. The affine-associativity K1 (P=kr^T@INV@diag(beta),
 * O=Mqk@INV@diag(beta)) is applied for the promoted shape and shrinks the
 * per-chunk serial work.
 *
 * The one dispatch decision the host DOES own is CP (context-parallel), because
 * it needs Host-visible per-sequence lengths and three extra device buffers.
 * Serving supplies trusted Host offsets and reuses a bounded plan/table cache;
 * standalone callers fall back to a varlen D2H read.  When engaged, Kernel2 is
 * replaced by the three-pass pipeline pre_scan -> merge -> segment (see the CP
 * launcher comments in kernels/kernel2_recurrence_nows.cu and kernel3_cp.cu).
 */
#include <torch/extension.h>
#include <ATen/cuda/CUDAEvent.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include "../../../ppu_torch_stream.h"
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <set>
#include <string_view>
#include <utility>
#include <vector>

#include "prefill/flashkdapro/common/launch_api.h"
#include "prefill/flashkdapro/common/conditioned_api.h"
#include "prefill/flashkdapro/tc02/dim64/launch.h"
#include "prefill/flashkdapro/common/bt64_workspace_abi.h"
#include "prefill/flashkdapro/common/runtime_arch.h"
#include "prefill/flashkdapro/common/strided_inputs.h"
#include "prefill/flashkdapro/common/graph_payload_owner.h"
#include "prefill/flashkdapro/common/tc02_prefill_cp_policy.h"
#include "op_forge_case.h"
#include "../../sanity_check.h"
#include "../../../bypass_exec.h"
#include "../../instrument.h"
#include "sanity_checks.h"

namespace {

namespace sp = pla::sanity::prefill;

// Preserve the tile-prefix position and append a bounded precision-request list.
// Keep the same internal ABI in bf16 allocation units; the K1 launcher derives
// the table address from the end of the per-(head,tile) byte-image slots.
int64_t tile_prefix_units(int N, bool is_varlen) {
    if (!is_varlen) return 0;
    int64_t bytes = (2 * int64_t(N + 1) * int64_t(sizeof(int32_t)) + 127) / 128 * 128;
    return bytes / int64_t(sizeof(at::BFloat16));
}

// ===================== CP (context-parallel) planning =====================
// CP trades total work for a shorter critical path: the recurrence is re-run
// 2.3x (a bias chain + a transition chain in pre_scan, then the real segment
// pass) but no chain is longer than one segment.  It therefore only pays off
// when the serial chain -- not the machine -- is the limit, i.e. when the plain
// grid (N, H, DV/BV) leaves the CUs starved.
//
// The gate below is a concurrency argument, not a shape whitelist:
//   chains  = N * H * (DV/BV)    independent CTAs the plain launch can offer
//   target  = CP_CTAS_PER_CU * cu_count   chains needed to saturate the CUs
//   mult    = ceil(target / chains)       how much CP would have to multiply it
// If mult is 1 the machine is already full and CP can only lose; CP is engaged
// once mult is large enough to repay the 2.3x re-run, and the segment length is
// floored so the merge chain and the per-segment fixed costs stay negligible.
//
// MEASURED CROSSOVER (PPU1.5 ZW-M890P card4, bf16, no_state == with_state to
// within noise, cp_crossover_sweep.py, oracle = best of a bv x segment-count
// sweep, quoted as best/serial for the two gate regimes slow|fast; "slow" keeps
// the pre_scan transition chain alive for the whole segment, "fast" lets it hit
// its exact zero-state early exit at once, so real traffic sits between them):
//
//   varlen, N=1 (what a Kimi-K3 B=1 prefill actually calls)
//     H=6    T=2K 1.24|1.25  4K 1.49|1.64  8K 1.73|2.20
//     H=12   T=2K 0.92|1.05  4K 1.04|1.25  8K 1.22|1.38  16K 1.33|1.51
//            T=32K 1.45|1.65
//     H=24   T=8K 0.85|0.97  16K 0.95|1.06  32K 1.01|1.10
//   fixed shape, N=1
//     H=6    T=4K 1.03|1.18  8K 1.19|1.44  16K 1.34|1.64  32K 1.58|1.83
//     H=12   T=4K 0.79|0.91  8K 0.91|1.05  16K 0.98|1.15  32K 1.11|1.25
//     H=24   T=4K 0.77|0.88  8K 0.81|0.97  16K 0.92|1.04  32K 0.99|1.08
//   varlen, N>=2
//     H=12,24 at N=2,4:  0.54-1.06 over T=4K..32K -- the fan-in already gives
//                  the plain launch N times the chains, so there is nothing to
//                  fill and CP only pays for the extra passes.
//     H=6 at N=2:  0.91|1.05 at 2K per sequence but 1.21|1.36 at 8K and
//                  1.33|1.49 at 16K -- still only 48 chains, so it wins exactly
//                  like the N=1/H=12 varlen case.  Hence the gate keys on the
//                  chain count and the per-sequence length, not on N.
//
// So CP is engaged for H<=12 only, when the plain launch offers at most 96
// chains and the longest sequence clears a floor that grows with that chain
// count (24 chains -> 2K tokens, 48 -> 4K, 96 -> 32K).  The one post-merge-tune
// exception is fixed N=1/H=12: its new BV16/256-thread merge moves the measured
// slow-decay crossover from 32K to 16K; 8K still regresses and stays off.
// H=24 is deliberately
// excluded: its best case is 1.10x in the most favourable gate regime and it
// regresses to 0.85x in the least, so there is nothing there worth the extra
// passes and the auxiliary state.
//
// CALIBRATION.  CP_CTAS_PER_CU=10 remains the generic occupancy target.  For
// Kimi-K3's production H=6/12, however, 13 segments is the PPU1.5 wave-aligned
// point: segment grid size is 13*H*4, exactly 8/16 waves on 39 CUs.  A new
// slow/fast, fixed/varlen, N=1/2 sweep found this point no worse at the capped
// short shapes and 2--16% faster at the long shapes than the old ceil(target /
// chains) result (9 segments for H12, 17 for H6).  Keep the generic formula for
// other head counts rather than extrapolating the Kimi calibration.
// CP_MIN_SEG_MULT=3 is the break-even of the 2.3x re-run plus the merge.
// PLA_FLASHKDA_CP_* overrides exist so the sweep needs no rebuild.
constexpr int KDA_CHUNK = 16;
constexpr int CP_CTAS_PER_CU = 10;
constexpr int CP_KIMI_SEG_MULT = 13;
constexpr int CP_MIN_SEG_TILES = 32;   // 512 tokens
constexpr int CP_MIN_SEG_MULT = 3;
constexpr int CP_MAX_H = 12;
constexpr int CP_FIXED_H12_MIN_SEQ_LEN = 16384;
constexpr int CP_RAGGED_H12_N2_MIN_SEQ_LEN = 6144;
constexpr int CP_RAGGED_H12_N3_MIN_SEQ_LEN = 4096;
constexpr int CP_RAGGED_WIDE_MIN_SEQ_LEN = 4096;
constexpr int64_t CP_MAX_AUX_BYTES = flashkda::KDA_MAX_AUX_BYTES;   // chain + carries

// tc01 AUTO is a conservative additive admission path, matching FlashQLA's
// legacy-plus-TFU model: shapes outside this measured interval remain serial,
// while mode=2 keeps the existing architecture-independent force semantics.
// Exact value "0" restores the prior tc01 AUTO-off behavior for live rollback.
constexpr const char* CP_TC01_AUTO_ENV = "PLA_FLASHKDA_CP_TC01_TFU_MODEL";
constexpr int CP_TC01_H8_N1_MIN_SEQ_LEN = 4096;
constexpr int CP_TC01_H8_N1_LONG_SEQ_LEN = 16384;
constexpr int CP_TC01_H8_SHORT_BV = 16;
constexpr int CP_TC01_H8_SHORT_MULT = 2;
constexpr int CP_TC01_H8_LONG_BV = 128;
constexpr int CP_TC01_H8_LONG_MULT = 16;

// The two axes of the gate, both taken from the measurements above.
//
// cp_plain_chains is the CTA count the plain K2 launch already offers: its DV
// split runs at BV32 for varlen and BV16 for fixed-shape H<=24 (see
// kernel2_recurrence_nows.cu), i.e. 4 resp. 8 slices per (sequence, head).
// Anything wider than 96 is beyond the measured win region -- H=24 fixed (192)
// and H=12 varlen at N=4 (192) both regress -- so it never engages.
//
// cp_min_seq_len is a floor on the LONGEST SEQUENCE, not on the token total:
// what CP shortens is one sequence's chain, so a wide batch of short sequences
// is exactly the case it cannot help (N=2/H=6/2048-per-sequence measures
// 0.91-1.05x while the same 48 chains at 8192 per sequence reach 1.18-1.49x).
constexpr int CP_CHAINS_MAX = 96;

int cp_plain_chains(int H, int N, bool is_varlen) {
    return N * H * (is_varlen ? 4 : 8);
}

int cp_min_seq_len(int chains) {
    if (chains <= 24) return 2048;
    if (chains <= 48) return 4096;
    if (chains <= CP_CHAINS_MAX) return 32768;
    return INT32_MAX;
}

int cp_min_seq_len_for_shape(int H, int N, bool is_varlen, int chains) {
    // H12/N2-3 can still be serial-tail bound when one sequence dominates the
    // packed batch.  plan_cp applies the exact host-visible dominance test;
    // this coarse floor only controls whether the cu_seqlens D2H is worthwhile.
    if (is_varlen && H == 12 && N == 2)
        return CP_RAGGED_H12_N2_MIN_SEQ_LEN;
    if (is_varlen && H == 12 && N == 3)
        return CP_RAGGED_H12_N3_MIN_SEQ_LEN;
    if (is_varlen && (H == 24 || H == 48) && N >= 2 && N <= 3)
        return CP_RAGGED_WIDE_MIN_SEQ_LEN;
    if (is_varlen && H == 12 && N > 3) return INT32_MAX;
    if (!is_varlen && N == 1 && H == 12)
        return CP_FIXED_H12_MIN_SEQ_LEN;
    return cp_min_seq_len(chains);
}

struct CpPlan {
    bool automatic_nt256 = false;
    bool automatic_short_merge = false;
    bool short_k1_lb8 = false;
    bool engage = false;
    bool has_empty_sequences = true;
    bool has_short_sequences = false;
    bool fma_front = false;
    int n_seg = 0;
    int bv = 32;
    // BT64-aligned schedule for the composed BT64xCP pipeline: every non-last
    // segment length is a multiple of 4 CH tiles (one BT64 block), and seg_bt
    // carries the per-segment BT64 descriptor consumed by the segment kernel.
    bool bt64_align = false;
    std::vector<int32_t> seg_tbl;   // n_seg * KDA_SEG_STRIDE
    std::vector<int32_t> seq_seg;   // N * 2 = {first segment, segment count}
    std::vector<int32_t> seg_bt;    // n_seg * KDA_SEG_BT_STRIDE (bt64_align)
};

int cp_env_int(const char* name, int fallback) {
    const char* e = getenv(name);
    return (e && e[0]) ? atoi(e) : fallback;
}

// K1 and K2 share a private workspace ABI. Decide its physical layout and
// raw/affine value semantics once, after the authoritative CP plan is known,
// and pass that immutable decision to both launchers. Diagnostic environments
// are changed only between calls; downstream getenv reads cannot split the
// producer and consumer contracts after this selection.
flashkda::KrWorkspaceLayout select_kr_workspace_layout(
    int T_total, int H, int N, int total_tiles, bool is_varlen,
    const CpPlan& cp) {
    using Layout = flashkda::KrWorkspaceLayout;
    if (cp.engage) return Layout::kNormalRaw;

    const bool is_tc01 =
        flashkda::host_runtime::current_device_is_tc01();
    // Freeze the established native affine value ABI on both architectures.
    // Packed H12/N1 is affine only on tc01; fixed H6/H12 is affine on both.
    const bool native_affine_shape = N == 1 && T_total >= 4096
        && ((!is_varlen && (H == 6 || H == 12))
            || (is_tc01 && is_varlen && H == 12));
    const char* enows = getenv("PLA_FLASHKDA_K2_NOWS");
    const char* edv = getenv("PLA_FLASHKDA_K2_DVSPLIT");
    const char* edk = getenv("PLA_FLASHKDA_K2_DKSPLIT");
    const char* eleader = getenv("PLA_FLASHKDA_K2_DKLEADER");
    const bool nows_ok = !(enows && enows[0] && atoi(enows) == 0);
    const bool affine_schedule_ok = native_affine_shape
        && cp_env_int("PLA_FLASHKDA_K1_THREADS", 128) == 128
        && nows_ok
        && (!(edv && edv[0]) || atoi(edv) == 16)
        && (!(edk && edk[0]) || atoi(edk) == 4)
        && (!(eleader && eleader[0]) || atoi(eleader) != 0);
    const Layout native_layout = affine_schedule_ok
        ? Layout::kNormalAffineP : Layout::kNormalRaw;

    if (!is_tc01) return native_layout;

    // The new contiguous affine-P layout is initially promoted for the packed
    // H12/N1 production ABI. Fixed shapes retain their validated native image.
    if (!is_varlen) return native_layout;

    // H12/N1 already uses the affine P=kr^T*INV*diag(beta) producer and the
    // BV16/DK4/dedicated-leader consumer. Store P as contiguous [DK,CH] without
    // changing its BF16 values or arithmetic. This path is independent of the
    // plain K1 FMA-front policy.
    const bool affine_shape = native_affine_shape;

    // Unset selects the proven automatic contiguous layouts; zero preserves
    // the established native physical image. A nonzero force request never
    // broadens either safe shape gate.
    if (cp_env_int("PLA_FLASHKDA_TC01_KR_TRANSPOSE", 1) == 0)
        return native_layout;

    if (affine_shape && affine_schedule_ok)
        return Layout::kContiguousAffineP;

    // The short packed H12/N1 rows are recurrence-latency bound but below the
    // affine crossover. A complete 105-case paired replay promoted BV16/DK2:
    // every row wins (minimum 1.052x, roughly 2x at 3--4K tokens). Keep raw
    // arithmetic and only materialize kr^T contiguously for that exact schedule.
    const bool short_h12_n1 = N == 1 && H == 12 && T_total < 4096;
    if (short_h12_n1) {
        const bool threads_ok =
            cp_env_int("PLA_FLASHKDA_K1_THREADS", 128) == 128;
        const bool bv16_ok = !(edv && edv[0]) || atoi(edv) == 16;
        const bool dk2_ok = !(edk && edk[0]) || atoi(edk) == 2;
        const bool no_leader =
            !(eleader && eleader[0]) || atoi(eleader) == 0;
        if (threads_ok && nows_ok && bv16_ok && dk2_ok && no_leader)
            return Layout::kContiguousRawKrT;
        return native_layout;
    }

    // Long H96/N<=3 recurrence remains dominated by the same strided kr^T
    // fragment loads. Keep each established schedule (N1 BV16/DK1, N2/N3
    // full-DV) and change only the private A image. The complete T>=8192
    // replay promoted this exact fan-in interval: 389/389 rows won, whereas
    // N>=4 was effectively flat and included small regressions.
    const bool long_h96 = H == 96 && N <= 3 && T_total >= 8192;
    if (long_h96) {
        const bool threads_ok =
            cp_env_int("PLA_FLASHKDA_K1_THREADS", 128) == 128;
        // N1 retains its established BV16/DK1 split; N>=2 retains full DV.
        const int expected_bv = N == 1 ? 16 : 0;
        const bool dv_ok = !(edv && edv[0]) || atoi(edv) == expected_bv;
        const bool dk_ok = !(edk && edk[0]) || atoi(edk) == 1;
        const bool no_leader =
            !(eleader && eleader[0]) || atoi(eleader) == 0;
        if (threads_ok && nows_ok && dv_ok && dk_ok && no_leader)
            return Layout::kContiguousRawKrT;
        return native_layout;
    }

    // These full-DV/NT128/DK1 rows keep their native schedule and change only
    // the private kr image.  Complete paired replays promoted three intervals:
    // H48/N3: 185/185, 1.0972x aggregate, 1.0211x minimum;
    // H24/N3: 160/160, 1.0918x aggregate, 1.0748x minimum;
    // H12/N9: 40/40 accuracy at warmup5/repeat20, 1.0287x aggregate, with
    //          the lone nominal loss measuring 0.012%.  Adjacent N stayed flat
    //          or contained material regressions and retain the native image.
    const bool promoted_full_dv_contiguous =
        (H == 48 && N == 3 && T_total >= 8192)
        || (H == 24 && N == 3 && T_total > 8192)
        || (H == 12 && N == 9 && T_total > 8192);
    if (promoted_full_dv_contiguous) {
        const bool threads_ok =
            cp_env_int("PLA_FLASHKDA_K1_THREADS", 128) == 128;
        const bool full_dv_ok =
            cp_env_int("PLA_FLASHKDA_K2_DVSPLIT", 0) == 0;
        const bool dk1_ok =
            cp_env_int("PLA_FLASHKDA_K2_DKSPLIT", 1) == 1;
        const bool no_leader =
            cp_env_int("PLA_FLASHKDA_K2_DKLEADER", 0) == 0;
        if (threads_ok && nows_ok && full_dv_ok && dk1_ok && no_leader)
            return Layout::kContiguousRawKrT;
        return native_layout;
    }

    // These five schedules are the long low-concurrency rows whose K2 state
    // update repeatedly reads kr^T through tc01's costly 256-byte column
    // stride.  Each maps to one existing nows specialization below.
    const bool bv32_dk2 = N == 2 && (H == 12 || H == 48);
    const bool bv32_dk1 = N == 3 && H == 12;
    const bool bv16_dk1 = (N == 2 && H == 24) || (N == 1 && H == 48);
    const bool target_shape = is_varlen && T_total >= 8192
        && (bv32_dk2 || bv32_dk1 || bv16_dk1)
        && int64_t(total_tiles) * int64_t(H) >= 384;
    if (!target_shape) return native_layout;

    // The transposed producer exists only in the 128-thread/CPC1 FMA front.
    // Respect every override that can steer K1 away from that specialization.
    if (cp_env_int("PLA_FLASHKDA_K1_FMA_SPLIT", 1) == 0
        || cp_env_int("PLA_FLASHKDA_K1_THREADS", 128) != 128
        || cp_env_int("PLA_FLASHKDA_K1_CPC", 1) != 1)
        return native_layout;

    // Each shape maps to one exact tc01 varlen nows BV/DK specialization. Keep
    // explicit K2 controls authoritative and fall back to the native raw ABI
    // whenever a caller asks for another schedule.
    const int expected_bv = bv16_dk1 ? 16 : 32;
    const int expected_dk = bv32_dk2 ? 2 : 1;
    if (!nows_ok
        || cp_env_int("PLA_FLASHKDA_K2_DVSPLIT", expected_bv) != expected_bv
        || cp_env_int("PLA_FLASHKDA_K2_DKSPLIT", expected_dk) != expected_dk
        || cp_env_int("PLA_FLASHKDA_K2_DKLEADER", 0) != 0)
        return native_layout;
    return Layout::kContiguousRawKrT;
}

bool use_tc01_bt64_candidate(
    int T_total, int H, int N, bool is_varlen,
    const CpPlan& cp, flashkda::KrWorkspaceLayout kr_layout) {
    const char* env = std::getenv("PLA_FLASHKDA_TC01_BT64");
    const bool opt_in = env && env[0] == '1' && env[1] == '\0';
    // When unset, auto-enable the validated GLM5.3 H8/H4, N1 ranges; an explicit value other than 1 keeps it off.
    if (env && !opt_in) return false;
    if (!flashkda::host_runtime::current_device_is_tc01()) return false;
    const bool cp_forced = cp_env_int("PLA_FLASHKDA_CP", 1) == 2;
    // GLM5.3 TP8 batch=1: every case with T>=256 is faster than the existing CH16/CP schedule; forced CP keeps its original semantics.
    const bool glm_h8_n1_auto = H == 8 && N == 1 && T_total >= 256
        && !cp_forced;
    // TP16 keeps the plain BT64 recurrence; the P1 state layout is enabled only on the TP8 entry.
    const bool glm_h4_n1_auto = H == 4 && N == 1 && T_total >= 256
        && !cp_forced;
    // H8 packed N2-4 and K3 H12/H24 N4 are still experimental entries, enabled only when BT64=1.
    const bool h8_packed_probe = H == 8 && N >= 2 && N <= 4 && T_total >= 64
        && !cp_forced;
    const bool k3_h12_n4_probe = H == 12 && N == 4 && T_total >= 8192
        && !cp.engage && !cp_forced;
    const bool k3_h24_n4_probe = H == 24 && N == 4 && T_total >= 8192
        && !cp.engage && !cp_forced;
    if (!is_varlen) return false;
    if (!(glm_h8_n1_auto || glm_h4_n1_auto
            || (opt_in && (h8_packed_probe || k3_h12_n4_probe || k3_h24_n4_probe))))
        return false;
    // Candidate 1 consumes the raw K1 value ABI. Both tc01 physical images are
    // supported by its streamed Kr loader; affine P/O has already overwritten
    // INV/beta and is therefore not a valid producer.
    return kr_layout == flashkda::KrWorkspaceLayout::kNormalRaw
        || kr_layout == flashkda::KrWorkspaceLayout::kContiguousRawKrT;
}

// Snapshot every environment-controlled planner input once per invocation.
// Besides making cache keys complete, this prevents one launch from observing
// a mixture of old and new values when an A/B harness updates the overrides.
struct CpConfig {
    bool automatic_nt256 = false;
    bool automatic_short_merge = false;
    bool short_k1_lb8 = false;
    int mode = 1;
    int bv = 32;
    int min_seg_tiles = CP_MIN_SEG_TILES;
    int max_h = CP_MAX_H;
    bool balance = false;
    bool mult_set = false;
    int mult = 0;
    bool tc01_auto_enabled = true;
    bool tc01_h8_n1_candidate = false;
    bool tc01_h8_n1_auto = false;
    bool k1_fma_enabled = true;
    int k1_threads = 128;
    int k1_cpc = 1;
    bool has_schedule_override = false;
    // Requested PLA_FLASHKDA_TC01_BT64_CP switch and its effective form: the
    // BT64-aligned segment schedule only exists inside the tc01 H8/N1 AUTO
    // candidate window.
    bool bt64_cp = false;
    bool bt64_align = false;

    bool operator==(const CpConfig& other) const {
        return short_k1_lb8 == other.short_k1_lb8 && automatic_short_merge == other.automatic_short_merge &&
               automatic_nt256 == other.automatic_nt256 && mode == other.mode && bv == other.bv &&
               min_seg_tiles == other.min_seg_tiles && max_h == other.max_h && balance == other.balance &&
               mult_set == other.mult_set && (!mult_set || mult == other.mult) &&
               tc01_auto_enabled == other.tc01_auto_enabled && tc01_h8_n1_candidate == other.tc01_h8_n1_candidate &&
               tc01_h8_n1_auto == other.tc01_h8_n1_auto && k1_fma_enabled == other.k1_fma_enabled &&
               k1_threads == other.k1_threads && k1_cpc == other.k1_cpc && bt64_cp == other.bt64_cp &&
               bt64_align == other.bt64_align;
    }
};

CpConfig cp_config_from_env() {
    CpConfig c;
    const auto read_override = [&](const char* key) -> const char* {
        const char* value = getenv(key);
        if (!value || !*value) return nullptr;
        c.has_schedule_override = true;
        return value;
    };
    const auto read_int = [&](const char* key, int fallback) {
        const char* value = read_override(key);
        return value ? atoi(value) : fallback;
    };
    c.mode = read_int("PLA_FLASHKDA_CP", 1);
    c.bv = read_int("PLA_FLASHKDA_CP_BV", 32);
    if (c.bv != 16 && c.bv != 32 && c.bv != 128) c.bv = 32;
    c.min_seg_tiles = read_int(
        "PLA_FLASHKDA_CP_SEG_TILES", CP_MIN_SEG_TILES);
    c.max_h = read_int("PLA_FLASHKDA_CP_MAX_H", CP_MAX_H);
    c.balance = read_int("PLA_FLASHKDA_CP_BALANCE", 0) != 0;
    const char* forced_mult = read_override("PLA_FLASHKDA_CP_MULT");
    c.mult_set = forced_mult != nullptr;
    if (c.mult_set) c.mult = atoi(forced_mult);
    const char* tc01_auto = getenv(CP_TC01_AUTO_ENV);
    c.tc01_auto_enabled = !(
        tc01_auto != nullptr && tc01_auto[0] == '0'
        && tc01_auto[1] == '\0');
    const char* k1_fma = read_override("PLA_FLASHKDA_K1_FMA_SPLIT");
    c.k1_fma_enabled = !(k1_fma && atoi(k1_fma) == 0);
    c.k1_threads = read_int("PLA_FLASHKDA_K1_THREADS", 128);
    c.k1_cpc = read_int("PLA_FLASHKDA_K1_CPC", 1);
    // Exact "1" opts the tc01 H8/N1 BT64 pipeline into the CP-composed segment
    // schedule; PLA_FLASHKDA_CP_MULT then sweeps the segment count.
    const char* bt64_cp = getenv("PLA_FLASHKDA_TC01_BT64_CP");
    c.bt64_cp = bt64_cp && bt64_cp[0] == '1' && bt64_cp[1] == '\0';
    return c;
}

CpConfig effective_cp_config(
    flashkda::host_runtime::PpuArchitecture architecture,
    int max_seq_len, int H, int N, bool is_varlen,
    const CpConfig& requested) {
    CpConfig effective = requested;
    const bool tc01_h8_n1_candidate =
        requested.mode == 1 && requested.tc01_auto_enabled
        && requested.k1_fma_enabled && requested.k1_threads == 128
        && requested.k1_cpc == 1
        && architecture == flashkda::host_runtime::PpuArchitecture::kTc01
        && is_varlen && H == 8 && N == 1;
    if (!tc01_h8_n1_candidate) return effective;

    effective.tc01_h8_n1_candidate = true;
    if (max_seq_len < CP_TC01_H8_N1_MIN_SEQ_LEN) return effective;

    effective.tc01_h8_n1_auto = true;
    effective.bt64_align = requested.bt64_cp;
    // The composed BT64xCP pipeline sweeps PLA_FLASHKDA_CP_MULT explicitly:
    // an operator-provided mult wins over the AUTO model, while bv keeps
    // following the sequence-length model for the CH16 pre_scan pass.
    if (requested.bt64_cp && requested.mult_set) {
        effective.bv = max_seq_len < CP_TC01_H8_N1_LONG_SEQ_LEN
            ? CP_TC01_H8_SHORT_BV : CP_TC01_H8_LONG_BV;
        return effective;
    }
    effective.mult_set = true;
    if (max_seq_len < CP_TC01_H8_N1_LONG_SEQ_LEN) {
        effective.bv = CP_TC01_H8_SHORT_BV;
        effective.mult = CP_TC01_H8_SHORT_MULT;
    } else {
        effective.bv = CP_TC01_H8_LONG_BV;
        effective.mult = CP_TC01_H8_LONG_MULT;
    }
    return effective;
}

struct CpPlanKey {
    int device = -1;
    int architecture = -1;
    int cu_count = 0;
    int T_total = 0;
    int H = 0;
    int N = 0;
    bool is_varlen = false;
    CpConfig config;
    std::vector<int64_t> raw_cu;

    bool operator==(const CpPlanKey& other) const {
        return device == other.device && architecture == other.architecture
            && cu_count == other.cu_count && T_total == other.T_total
            && H == other.H && N == other.N
            && is_varlen == other.is_varlen && config == other.config
            && raw_cu == other.raw_cu;
    }
};

using CpStreamKey = std::pair<int, int64_t>;

struct CachedCpPlan {
    CpPlan plan;
    torch::Tensor seg_tbl_d;
    torch::Tensor seq_seg_d;
    torch::Tensor seg_bt_d;         // defined only for bt64_align plans
    std::shared_ptr<at::cuda::CUDAEvent> ready_event;
    bool ready_complete = false;  // Set before publication; read under stream_mutex.
    std::set<CpStreamKey> active_streams;
    std::mutex stream_mutex;
};

struct CpPlanCacheEntry {
    CpPlanKey key;
    std::shared_ptr<CachedCpPlan> value;
};

struct CpPlanCacheState {
    std::mutex mutex;
    std::vector<CpPlanCacheEntry> entries;  // MRU first
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t evictions = 0;
    uint64_t d2h_reads = 0;
    uint64_t h2d_tables = 0;
};

// Intentionally process-lifetime: destroying CUDA tensors from a DSO static
// after the CUDA runtime has started shutting down is not safe.  Capacity is
// tiny and the process releases the retained allocations at exit.
CpPlanCacheState& cp_plan_cache_state() {
    static auto* state = new CpPlanCacheState();
    return *state;
}

int cp_plan_cache_capacity() {
    return std::max(0, std::min(
        cp_env_int("PLA_FLASHKDA_CP_PLAN_CACHE_SIZE", 4), 16));
}

// seq_len_host must hold N lengths; tok_begin_host the N absolute token offsets.
CpPlan plan_cp(const std::vector<int64_t>& seq_len,
               const std::vector<int64_t>& tok_begin,
               int T_total, int H, bool is_varlen, int cu_count,
               const CpConfig& config) {
    CpPlan p;
    const int N = int(seq_len.size());
    // 0 = off, 1 = auto (default), 2 = force whenever a split is possible.
    const int mode = config.mode;
    p.automatic_nt256 = config.automatic_nt256;
    p.automatic_short_merge = config.automatic_short_merge;
    p.short_k1_lb8 = config.short_k1_lb8;
    if (mode == 0 || N == 0) return p;

    // BV32 unconditionally.  This used to mirror the plain K2's auto_bv, which
    // picks BV16 for fixed-shape H<=24 -- but BV16 was measurably the wrong tile
    // for CP: on the fixed-shape sweep it dragged AUTO down to 0.77-0.86x of
    // serial while the same shapes reach 1.11-1.25x at BV32, and BV32 was the
    // oracle's choice on every point of every sweep.  CP has one third of the
    // chains per pass to hide, so it wants the wider tile, not the finer split.
    p.bv = config.bv;

    std::vector<int> seq_tiles(N);
    std::vector<int> ws_tile_base(N);   // == K1's tile_prefix (exclusive scan)
    // Independent ceil(seq_len/BT64) exclusive scan.  The BT64 block index of
    // a segment cannot be derived from the CH16 workspace prefix because every
    // sequence tail is ragged against the 64-token grid.
    std::vector<int> seq_bt_base(N);
    int64_t tile_sum = 0;
    int64_t bt_sum = 0;
    int max_seq_tiles = 0;
    p.has_empty_sequences = false;
    for (int i = 0; i < N; ++i) {
        seq_tiles[i] = int((seq_len[i] + KDA_CHUNK - 1) / KDA_CHUNK);
        p.has_empty_sequences |= seq_tiles[i] == 0;
        p.has_short_sequences |= seq_len[i] > 0 && seq_len[i] <= flashkda::KDA_DIRECT_MAX_TOKENS;
        ws_tile_base[i] = int(tile_sum);
        tile_sum += seq_tiles[i];
        seq_bt_base[i] = int(bt_sum);
        bt_sum += (seq_len[i] + flashkda::BT64_CHUNK - 1)
            / flashkda::BT64_CHUNK;
        max_seq_tiles = std::max(max_seq_tiles, seq_tiles[i]);
    }
    const bool ragged_small_batch = is_varlen && N >= 2 && N <= 3
        && (H == 12 || H == 24 || H == 48);
    // The H12/N3 serial path remains below the 1.20 acceptance target even for
    // balanced triples, so all sufficiently long triples use CP.  H24/H48
    // already have enough plain chains for balanced batches; only their
    // measured dominant-tail window benefits after paying the CP passes.
    const int64_t max_seq_tokens = int64_t(max_seq_tiles) * KDA_CHUNK;
    const bool ragged_cp_shape = ragged_small_batch && (
        (H == 12 && (N == 3 || max_seq_tokens * 5 >= int64_t(T_total) * 3))
        || (H != 12 && N == 2
            && max_seq_tokens * 5 >= int64_t(T_total) * 4)
        || (H != 12 && N == 3
            && max_seq_tokens * 20 >= int64_t(T_total) * 13));

    const int zsplit = 128 / p.bv;
    const int64_t chains = int64_t(N) * H * zsplit;
    const int64_t target = int64_t(CP_CTAS_PER_CU) * std::max(cu_count, 1);
    int mult = int((target + chains - 1) / chains);
    if (H == 6 || H == 12) mult = CP_KIMI_SEG_MULT;
    const int min_seg_tiles = config.min_seg_tiles;
    // Never shorten the longest sequence past the segment floor.
    mult = std::min(mult, std::max(1, max_seq_tiles / std::max(min_seg_tiles, 1)));
    if (mode == 1 && ragged_cp_shape && !config.mult_set) {
        // Proportional segmentation below turns `mult` into a target segment
        // length.  Pick it so the resulting segment CTA grid lands near the
        // measured complete-wave points.  The optimal total-segment target
        // falls as H grows because every segment already fans out over H*4
        // BV32 chains: H12/N3=13, H24=9, and H48=8.  Thirteen also avoids
        // the 11-vs-13 equidistant tie seen on two-nearly-equal H12 triples.
        // This automatically chooses 5 for a 97/3 split, 4 for 68/32, and 6
        // for a representative 64/26/10 split instead of a shape whitelist.
        // Short (~8K-token) N2 chains need one more complete resident wave to
        // amortize the fixed CP passes; long N2 chains are fastest at six.
        const int target_segments = H == 12
            ? (N == 2 ? (max_seq_tiles <= 512 ? 10 : 6) : 13)
            : (H == 24 ? 9 : 8);
        int best_mult = 2, best_distance = INT32_MAX;
        const int max_mult = std::min(
            CP_KIMI_SEG_MULT,
            std::max(2, max_seq_tiles / std::max(min_seg_tiles, 1)));
        for (int candidate = 2; candidate <= max_mult; ++candidate) {
            const int target_tiles = std::max(
                min_seg_tiles,
                (max_seq_tiles + candidate - 1) / candidate);
            int predicted_segments = 0;
            for (int tiles : seq_tiles) {
                const int desired = std::max(
                    1, (tiles + target_tiles - 1) / target_tiles);
                const int floor_cap = std::max(
                    1, tiles / std::max(min_seg_tiles, 1));
                predicted_segments += std::min(
                    candidate, std::min(desired, floor_cap));
            }
            const int distance = std::abs(predicted_segments - target_segments);
            if (distance < best_distance) {
                best_distance = distance;
                best_mult = candidate;
            }
        }
        mult = best_mult;
    }
    if (config.mult_set) mult = config.mult;
    if (mult < 2) return p;
    // AUTO only engages inside the measured win region: the plain launch must be
    // narrow enough to leave the CUs starved, the longest sequence long enough
    // for the split to repay the extra passes, and the head count inside the
    // range where CP was measured to win at all.  mode==2 (the sweep's force)
    // keeps only the structural mult>=2 requirement.
    const int plain_chains = cp_plain_chains(H, N, is_varlen);
    const int min_seq_len = cp_min_seq_len_for_shape(
        H, N, is_varlen, plain_chains);
    if (mode == 1 && config.tc01_h8_n1_candidate
        && !config.tc01_h8_n1_auto)
        return p;
    if (mode == 1
        && ((H > config.max_h
             && !ragged_cp_shape)
            || (plain_chains > CP_CHAINS_MAX && !ragged_cp_shape)
            || (ragged_small_batch && !ragged_cp_shape)
            || int64_t(max_seq_tiles) * KDA_CHUNK < min_seq_len
            || (!config.tc01_h8_n1_auto
                && mult < CP_MIN_SEG_MULT)))
        return p;

    // ---- segmentation ----
    // Split each sequence into whole CH tiles; only its LAST segment may end on
    // a partial tile, which is exactly the invariant the segment kernel's
    // `actual = min(CH, seg_len - t*CH)` tail handling expects.
    //
    // The proportional mode is an A/B-able load-balancing planner for ragged
    // batches.  The old planner assigns the same segment count to every long
    // sequence, which needlessly re-runs a 10K tail five times merely because a
    // different sequence is 22K.  Instead, derive a target segment length from
    // the longest chain and give each sequence only enough segments to meet it.
    // The min-segment cap keeps every segment amortized just as before.
    const bool proportional = ragged_cp_shape || mode == 2 || config.balance;
    const int target_seg_tiles = std::max(
        min_seg_tiles, (max_seq_tiles + mult - 1) / mult);
    // CH16 tiles per BT64 block; the bt64_align quantization unit.
    constexpr int kBt64Tiles = flashkda::BT64_CHUNK / KDA_CHUNK;
    static_assert(flashkda::BT64_CHUNK % KDA_CHUNK == 0,
                  "BT64 blocks must be whole CH tiles");
    p.seq_seg.resize(size_t(N) * 2);
    for (int i = 0; i < N; ++i) {
        const int tiles = seq_tiles[i];
        const int max_segs_by_floor = std::max(
            1, tiles / std::max(min_seg_tiles, 1));
        const int desired_segs = proportional
            ? std::max(1, (tiles + target_seg_tiles - 1) / target_seg_tiles)
            : mult;
        int segs = std::min(mult, std::min(desired_segs, max_segs_by_floor));
        p.seq_seg[size_t(i) * 2 + 0] =
            int32_t(p.seg_tbl.size() / flashkda::KDA_SEG_STRIDE);
        p.seq_seg[size_t(i) * 2 + 1] = int32_t(segs);
        const int base = tiles / segs, rem = tiles % segs;
        int tile_off = 0;
        for (int s = 0; s < segs; ++s) {
            const bool last = (s == segs - 1);
            int seg_tiles = base + (s < rem ? 1 : 0);
            if (config.bt64_align && !last) {
                // Quantize every non-last segment to whole BT64 blocks.  The
                // floor keeps the CP invariant: segs <= tiles/min_seg_tiles
                // gives a remaining average >= min_seg_tiles (32) tiles per
                // segment at every step, the round-down to a 4-tile multiple
                // drops at most 3, and induction on tile_off keeps the tail
                // segment non-empty above the same floor.
                const int left = segs - s;
                const int share = (tiles - tile_off) / left;
                seg_tiles = std::max(kBt64Tiles, share / kBt64Tiles * kBt64Tiles);
            }
            const int64_t begin = tok_begin[i] + int64_t(tile_off) * KDA_CHUNK;
            const int64_t len = last
                ? seq_len[i] - int64_t(tile_off) * KDA_CHUNK
                : int64_t(seg_tiles) * KDA_CHUNK;
            const size_t seg_base = p.seg_tbl.size();
            p.seg_tbl.resize(seg_base + flashkda::KDA_SEG_STRIDE);
            p.seg_tbl[seg_base + flashkda::KDA_SEG_TOK] = int32_t(begin);
            p.seg_tbl[seg_base + flashkda::KDA_SEG_LEN] = int32_t(len);
            // Absolute workspace tile index.  K1 lays tiles out as
            // tile_prefix[seq] + local_tile for varlen and 0 + tile for N==1,
            // and tile_prefix is the same exclusive ceil-div scan built here.
            p.seg_tbl[seg_base + flashkda::KDA_SEG_WSBASE] =
                int32_t(ws_tile_base[i] + tile_off);
            // Slot in final_state, or -1 to skip the 32 KiB state store.  It
            // doubles as pre_scan's "this segment has no consumer" marker.
            p.seg_tbl[seg_base + flashkda::KDA_SEG_OUTSLOT] =
                last ? int32_t(i) : int32_t(-1);
            if (config.bt64_align) {
                // tile_off is always a whole BT64 block here: it starts at 0
                // and every preceding segment length was quantized, so the
                // local BT64 block index is exact.
                const size_t bt_desc = p.seg_bt.size();
                p.seg_bt.resize(bt_desc + flashkda::KDA_SEG_BT_STRIDE);
                p.seg_bt[bt_desc + flashkda::KDA_SEG_BT_TOK] = int32_t(begin);
                p.seg_bt[bt_desc + flashkda::KDA_SEG_BT_LEN] = int32_t(len);
                p.seg_bt[bt_desc + flashkda::KDA_SEG_BT_WSBASE] =
                    int32_t(ws_tile_base[i] + tile_off);
                p.seg_bt[bt_desc + flashkda::KDA_SEG_BT_BTBASE] =
                    int32_t(seq_bt_base[i] + tile_off / kBt64Tiles);
                p.seg_bt[bt_desc + flashkda::KDA_SEG_BT_OUTSLOT] =
                    last ? int32_t(i) : int32_t(-1);
            }
            tile_off += seg_tiles;
        }
    }
    p.n_seg = int(p.seg_tbl.size() / flashkda::KDA_SEG_STRIDE);
    if (p.n_seg <= N) { p.n_seg = 0; p.seg_tbl.clear(); p.seq_seg.clear();
                        p.seg_bt.clear(); return p; }

    // chain_state [2,n_seg,H,128,128] + carries [n_seg,H,128,128] bf16.
    const int64_t aux_bytes =
        int64_t(3) * p.n_seg * H * 128 * 128 * int64_t(sizeof(at::BFloat16));
    if (aux_bytes > CP_MAX_AUX_BYTES) {
        p.n_seg = 0; p.seg_tbl.clear(); p.seq_seg.clear();
        p.seg_bt.clear(); return p;
    }
    p.engage = true;
    p.fma_front = config.tc01_h8_n1_auto;
    p.bt64_align = config.bt64_align;
    return p;
}

// PPU CU count is an occupancy input to the CP segment planner only.  It is
// deliberately independent of architecture detection, which uses the runtime
// compute-capability attributes in common/runtime_arch.h.
int cp_cu_count() {
    const int device = flashkda::host_runtime::current_device();
    auto query = [device]() {
        const int count = flashkda::host_runtime::device_attribute(
            device, hggcDevAttrMultiProcessorCount,
            "hggcDeviceGetAttribute(hggcDevAttrMultiProcessorCount)");
        if (count <= 0) {
            throw std::runtime_error(
                std::string("FlashKDApro CP planner: logical PPU device ")
                + std::to_string(device)
                + " reported invalid multiprocessor count "
                + std::to_string(count));
        }
        return count;
    };
    if (device < 0 || device >= flashkda::host_runtime::kMaxCachedDevices) {
        return query();
    }
    static std::once_flag queried[
        flashkda::host_runtime::kMaxCachedDevices];
    static int cached[flashkda::host_runtime::kMaxCachedDevices] = {};
    std::call_once(queried[device], [&]() { cached[device] = query(); });
    return cached[device];
}

// Share one eligibility decision across the CP and K2 selectors. Its lifetime
// preserves per-device CU counts and environment overrides between forwards.
struct Tc02Schedule {
    const CpConfig requested = cp_config_from_env();

    bool uses_measured_defaults() const {
        if (!measured_defaults.has_value()) measured_defaults = check_measured_defaults();
        return *measured_defaults;
    }

private:
    bool check_measured_defaults() const {
        if (requested.has_schedule_override || cp_cu_count() != 39) return false;
        for (const char* key : {"PLA_FLASHKDA_CP_STATE_FP16", "PLA_FLASHKDA_TC02_CP_FULL_DV_NT256",
                "PLA_FLASHKDA_K2_NOWS", "PLA_FLASHKDA_K2_DVSPLIT", "PLA_FLASHKDA_K2_DKSPLIT",
                "PLA_FLASHKDA_K2_DKLEADER"}) {
            const char* value = getenv(key);
            if (value && *value) return false;
        }
        return true;
    }

    mutable c10::optional<bool> measured_defaults;
};

// Trusted host offsets allow tc02 to select a CP schedule before any
// device-side metadata read.
CpConfig tc02_measured_cp_config(CpConfig config, int T, int H, int N, bool varlen,
        flashkda::host_runtime::PpuArchitecture arch,
        const c10::optional<std::vector<int64_t>>& raw, double lower_bound,
        const Tc02Schedule& schedule) {
    if (lower_bound != -5.0 || config.mode != 1 || !varlen || !raw || raw->size() != size_t(N + 1) ||
        arch != flashkda::host_runtime::PpuArchitecture::kTc02)
        return config;
    struct Entry {
        int h, n, t, mult;
        int ends[17];
        int short_min_tiles = 0;
        bool short_k1_lb8 = false;
        int short_bv = 32;
        int long_min_tiles = 0;
        bool sync_merge = false;
    };
    static constexpr Entry settings[] = {
        {4, 2, 2392, 8, {0, 315, 2392}, 12, false, 64},
        {4, 2, 1874, 8, {0, 436, 1874}, 12, false, 64},
        {4, 2, 2310, 8, {0, 872, 2310}, 12, false, 64},
        {4, 2, 2092, 8, {0, 654, 2092}, 12, false, 64},
        {4, 2, 1162, 4, {0, 363, 1162}, 8, false, 64},
        {4, 2, 1646, 8, {0, 847, 1646}, 12, false, 64},
        {4, 4, 6330, 4, {0, 1526, 2964, 4532, 6330}, 8, false, 64},
        {4, 2, 1525, 4, {0, 726, 1525}, 8, false, 64},
        {4, 4, 6548, 4, {0, 1744, 3182, 4750, 6548}, 8, false, 64},
        {4, 6, 8136, 6, {0, 436, 1874, 3442, 5240, 7008, 8136}, 8, false, 64},
        {4, 5, 8192, 6, {0, 1744, 3182, 4750, 6548, 8192}, 8, false, 64},
        {4, 6, 8192, 6, {0, 1526, 2964, 4532, 6330, 8098, 8192}, 8, false, 64},
        {4, 6, 8192, 6, {0, 1308, 2746, 4314, 6112, 7880, 8192}, 8, false, 64},
        {4, 7, 8192, 4, {0, 436, 1874, 3442, 5240, 7008, 8136, 8192}, 8, false, 64},
        {4, 6, 8192, 6, {0, 1090, 2528, 4096, 5894, 7662, 8192}, 8, false, 64},
        {8, 2, 1874, 4, {0, 436, 1874}, 8, false, 64},
        {8, 1, 969, 8, {0, 969}, 12, false, 64},
        {8, 1, 945, 6, {0, 945}, 8, false, 64},
        {8, 2, 4282, 4, {0, 2205, 4282}, 8, false, 64},
        {8, 2, 1041, 8, {0, 242, 1041}, 12, false, 64},
        {8, 2, 3967, 4, {0, 1890, 3967}, 8, false, 64},
        {8, 2, 1162, 8, {0, 363, 1162}, 12, false, 64},
        {8, 2, 1283, 4, {0, 484, 1283}, 8, false, 64},
        {8, 2, 1646, 4, {0, 847, 1646}, 8, false, 64},
        {8, 2, 1404, 4, {0, 605, 1404}, 8, false, 64},
        {8, 2, 1525, 4, {0, 726, 1525}, 8, false, 64},
        {8, 3, 3442, 6, {0, 436, 1874, 3442}, 8, false, 64},
        {8, 2, 2964, 4, {0, 1526, 2964}, 8, false, 64},
        {8, 3, 3660, 6, {0, 654, 2092, 3660}, 8, false, 64},
        {12, 3, 6547, 4, {0, 2205, 4282, 6547}, 8, false, 64},
        {12, 1, 1291, 4, {0, 1291}, 8, false, 64},
        {12, 1, 1308, 4, {0, 1308}, 8, false, 64},
        {12, 1, 1260, 4, {0, 1260}, 8, false, 64},
        {12, 3, 6232, 4, {0, 1890, 3967, 6232}, 8, false, 64},
        {12, 1, 1235, 4, {0, 1235}, 8, false, 64},
        {12, 2, 2392, 4, {0, 315, 2392}, 8, false, 64},
        {12, 3, 5602, 4, {0, 1260, 3337, 5602}, 8, false, 64},
        {12, 2, 2707, 4, {0, 630, 2707}, 8, false, 64},
        {12, 1, 799, 8, {0, 799}, 12, false, 64},
        {12, 2, 3022, 4, {0, 945, 3022}, 8, false, 64},
        {12, 2, 920, 4, {0, 121, 920}, 8, false, 64, 0, false},
        {12, 2, 3337, 6, {0, 1260, 3337}, 8, false, 64},
        {12, 1, 702, 4, {0, 702}, 8, false, 64},
        {12, 2, 1283, 8, {0, 484, 1283}, 12, false, 64},
        {12, 2, 2092, 4, {0, 654, 2092}, 8, false, 64},
        {12, 1, 726, 4, {0, 726}, 8, false, 64},
        {12, 2, 1041, 8, {0, 242, 1041}, 12, false, 64},
        {12, 2, 1162, 8, {0, 363, 1162}, 12, false, 64},
        {12, 1, 654, 4, {0, 654}, 8, false, 64},
        {12, 1, 630, 4, {0, 630}, 8, false, 64},
        {6, 3, 4972, 4, {0, 630, 2707, 4972}, 8, false, 64},
        {6, 3, 5287, 4, {0, 945, 3022, 5287}, 8, false, 64},
        {6, 3, 5602, 8, {0, 1260, 3337, 5602}, 12, false, 64},
        {6, 3, 4657, 6, {0, 315, 2392, 4657}, 8, false, 64},
        {6, 2, 1283, 4, {0, 484, 1283}, 8, false, 64},
        {6, 2, 1404, 8, {0, 605, 1404}, 12, false, 64},
        {6, 3, 6232, 4, {0, 1890, 3967, 6232}, 8, false, 64},
        {6, 2, 1525, 4, {0, 726, 1525}, 8, false, 64},
        {6, 4, 5022, 4, {0, 218, 1656, 3224, 5022}, 8, false, 64},
        {6, 3, 4750, 4, {0, 1744, 3182, 4750}, 8, false, 64},
        {6, 4, 5240, 4, {0, 436, 1874, 3442, 5240}, 8, false, 64},
        {6, 4, 5458, 6, {0, 654, 2092, 3660, 5458}, 8, false, 64},
        {6, 3, 4532, 4, {0, 1526, 2964, 4532}, 8, false, 64},
        {6, 4, 5676, 6, {0, 872, 2310, 3878, 5676}, 8, false, 64},
        {6, 4, 5894, 6, {0, 1090, 2528, 4096, 5894}, 8, false, 64},
        {6, 4, 6112, 6, {0, 1308, 2746, 4314, 6112}, 8, false, 64},
        {6, 4, 6330, 6, {0, 1526, 2964, 4532, 6330}, 8, false, 64},
        {32, 2, 2392, 6, {0, 315, 2392}, 8, false, 64},
        {32, 2, 3539, 6, {0, 823, 3539}, 8, false, 64},
        {16, 1, 2398, 4, {0, 2398}, 8, false, 64},
        {16, 1, 2470, 4, {0, 2470}, 8, false, 64},
        {16, 1, 2423, 4, {0, 2423}, 8, false, 64},
        {16, 1, 2385, 4, {0, 2385}, 8, false, 64},
        {16, 1, 2108, 4, {0, 2108}, 8, false, 64},
        {16, 1, 969, 4, {0, 969}, 8, false, 64},
        {16, 1, 1788, 4, {0, 1788}, 8, false, 64},
        {16, 1, 1817, 4, {0, 1817}, 8, false, 64},
        {16, 1, 993, 4, {0, 993}, 8, false, 64},
        {16, 1, 945, 4, {0, 945}, 8, false, 64},
        {16, 1, 847, 4, {0, 847}, 8, false, 64},
        {16, 1, 1647, 4, {0, 1647}, 8, false, 64},
        {16, 2, 2392, 6, {0, 315, 2392}, 8, false, 64},
        {16, 1, 872, 4, {0, 872}, 8, false, 64},
        {16, 1, 799, 8, {0, 799}, 12, false, 64},
        {16, 1, 896, 4, {0, 896}, 8, false, 64},
        {16, 1, 1599, 4, {0, 1599}, 8, false, 64},
        {16, 1, 823, 8, {0, 823}, 12, false, 64},
        {16, 1, 1526, 4, {0, 1526}, 8, false, 64},
        {16, 1, 702, 4, {0, 702}, 8, false, 64},
        {16, 1, 726, 4, {0, 726}, 8, false, 64},
        {4, 1, 2035, 8, {0, 2035}, 16, false, 32, 0, false},
        {4, 2, 3864, 8, {0, 508, 3864}, 16, false, 32, 0, true},
        {6, 2, 3864, 8, {0, 508, 3864}, 4, false, 32, 0, true},
        {4, 3, 8192, 8, {0, 4071, 7427, 8192}, 0, false, 32, 16},
        {8, 1, 4071, 12, {0, 4071}, 0, false, 32, 32},
        {6, 3, 16384, 8, {0, 4770, 12633, 16384}, 0, false, 32, 32},
        {16, 1, 13911, 4, {0, 13911}, 32, false, 32, 0, true},
        {6, 4, 22884, 8, {0, 993, 7546, 14692, 22884}, 0, false, 32, 32},
        {16, 2, 8192, 12, {0, 7950, 8192}, 0, false, 32, 32},
        {8, 4, 16384, 12, {0, 1093, 8301, 16161, 16384}, 0, false, 32, 32},
        {8, 3, 16384, 8, {0, 7950, 14503, 16384}, 0, false, 32, 32},
        {16, 2, 9394, 12, {0, 2186, 9394}, 0, false, 32, 32},
        {4, 3, 32768, 20, {0, 3777, 28680, 32768}, 0, false, 32, 32},
        {16, 2, 32768, 16, {0, 25440, 32768}, 0, false, 32, 32},
        {6, 1, 1017, 6, {0, 1017}, 8},
        {4, 1, 1017, 8, {0, 1017}, 4, true},
        {4, 2, 920, 8, {0, 121, 920}, 4, true},
        {12, 1, 823, 5, {0, 823}, 8, true, 64},
        {8, 2, 920, 4, {0, 121, 920}, 8, true, 64},
        {8, 2, 1768, 4, {0, 969, 1768}, 8, false, 64},
        {16, 1, 1017, 4, {0, 1017}, 8, false, 64},
        {8, 1, 1017, 5, {0, 1017}, 8, true},
        {4, 2, 1768, 5, {0, 969, 1768}, 8, true},
        {6, 2, 920, 5, {0, 121, 920}, 8, true},
        {4, 4, 24872, 8, {0, 2981, 9534, 16680, 24872}},
        {4, 4, 32768, 12, {0, 2187, 16604, 32325, 32768}},
        {4, 16, 31815, 24, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 31815}},
        {6, 3, 32768, 16, {0, 3976, 30191, 32768}},
        {6, 3, 32768, 24, {0, 3777, 28680, 32768}},
        {6, 4, 32768, 8, {0, 2187, 16604, 32325, 32768}},
        {6, 16, 31815, 16, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 31815}},
        {8, 2, 8192, 12, {0, 7950, 8192}},
        {8, 2, 32768, 20, {0, 25043, 32768}},
        {8, 2, 32768, 24, {0, 31801, 32768}},
        {8, 4, 32768, 12, {0, 2187, 16604, 32325, 32768}},
        {8, 16, 31815, 12, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 31815}},
        {12, 16, 31815, 16, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 31815}},
        {16, 1, 7949, 12, {0, 7949}},
        {16, 1, 31801, 12, {0, 31801}},
        {16, 2, 32768, 20, {0, 31801, 32768}},
        {16, 16, 31815, 20, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 31815}},
        {24, 1, 7949, 8, {0, 7949}},
        {24, 1, 31801, 8, {0, 31801}},
        {24, 16, 31815, 16, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 31815}},
        {32, 2, 8192, 8, {0, 7950, 8192}},
        {32, 2, 32768, 8, {0, 30209, 32768}},
        {32, 2, 32768, 8, {0, 25440, 32768}},
        {32, 2, 32768, 8, {0, 31801, 32768}},
        {32, 16, 31815, 16, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 31815}}
    };
    const auto apply = [&](const Entry& e) {
        if (!schedule.uses_measured_defaults()) return;
        const bool short_merge = e.short_min_tiles != 0;
        if (short_merge) {
            const char* async_override = getenv("PLA_FLASHKDA_TC02_CP_ASYNC_MERGE");
            if (config.bt64_cp || (async_override && *async_override)) return;
            config.min_seg_tiles = e.short_min_tiles;
        } else if (e.long_min_tiles) {
            config.min_seg_tiles = e.long_min_tiles;
        }
        config.mode = 2;
        config.bv = short_merge ? e.short_bv : 128;
        config.automatic_short_merge = short_merge && !e.sync_merge;
        config.short_k1_lb8 = e.short_k1_lb8;
        config.mult = e.mult;
        config.mult_set = true;
        config.automatic_nt256 = !short_merge;
    };
    const auto matches = [&](const Entry& e) {
        return H == e.h && N == e.n && T == e.t &&
               std::equal(raw->begin(), raw->end(), e.ends);
    };
    for (const auto& e : settings) {
        if (matches(e)) {
            apply(e);
            return config;
        }
    }
    if (H > 32 || N <= 0 || N > 16 || T < 320 || T > 65536 ||
        raw->front() != 0 || raw->back() != T || config.bt64_cp)
        return config;
    int64_t longest = 0;
    int shortest_tiles = T;
    int total_tiles = 0;
    for (int i = 0; i < N; ++i) {
        const int64_t start = (*raw)[i], end = (*raw)[i + 1];
        if (start < 0 || end < start || end > T) return config;
        longest = std::max(longest, end - start);
        const int tiles = int((end - start + KDA_CHUNK - 1) / KDA_CHUNK);
        shortest_tiles = std::min(shortest_tiles, tiles);
        total_tiles += tiles;
    }
    if (shortest_tiles > 0) {
        const auto policy = flashkda::host_runtime::tc02_prefill_cp_policy(
            H, N, int((longest + KDA_CHUNK - 1) / KDA_CHUNK), shortest_tiles, total_tiles);
        if (policy.mult) {
            apply({H, N, T, policy.mult, {}, policy.min_segment_tiles, policy.short_k1_lb8, 64});
            return config;
        }
    }
    if (T < 4096) return config;
    // The full-DV pass wins on long chains. A finer DV split exposes more
    // independent work before that path amortizes its prescan.
    const bool long_chain = longest >= 8192;
    const bool short_chain = 4096 <= longest && longest <= 6000;
    if ((!long_chain && !short_chain) || !schedule.uses_measured_defaults()) return config;
    const char* async_override = getenv("PLA_FLASHKDA_TC02_CP_ASYNC_MERGE");
    if (async_override && *async_override) return config;
    config.mode = 2;
    config.mult_set = true;
    config.mult = long_chain ? 12 : 8;
    config.bv = long_chain ? 128 : 32;
    config.min_seg_tiles = long_chain ? 32 : 16;
    config.automatic_nt256 = long_chain;
    config.automatic_short_merge = short_chain;
    return config;
}

// The complete host-only candidate gate.  Raw offsets are only resolved after
// this passes, so non-target shapes never pay a varlen cu_seqlens D2H read.
bool cp_dispatch_candidate(
    int T_total, int H, int N, bool is_varlen,
    flashkda::host_runtime::PpuArchitecture architecture,
    const CpConfig& config) {
    const int mode = config.mode;
    // tc01 AUTO is an additive, measured gate. The prior blanket-disable remains
    // available through the exact-zero rollback, and every non-H8/N1 shape stays
    // serial. mode==2 remains the architecture-independent diagnostic override.
    if (mode == 1
        && architecture == flashkda::host_runtime::PpuArchitecture::kTc01) {
        return config.tc01_auto_enabled && config.k1_fma_enabled
            && config.k1_threads == 128 && config.k1_cpc == 1
            && is_varlen && H == 8 && N == 1
            && T_total >= CP_TC01_H8_N1_MIN_SEQ_LEN;
    }
    const bool candidate = mode != 0 && T_total > 0
        && (mode == 2
            ? T_total >= 2 * KDA_CHUNK
            // T_total >= the per-sequence floor is a necessary condition for the
            // real max_seq_len test in plan_cp, so this only skips the varlen
            // cu_seqlens D2H read for shapes that could never engage.
            : ((H <= config.max_h
                || (is_varlen && N >= 2 && N <= 3
                    && (H == 12 || H == 24 || H == 48)))
               && (cp_plain_chains(H, N, is_varlen) <= CP_CHAINS_MAX
                   || (is_varlen && N >= 2 && N <= 3
                       && (H == 12 || H == 24 || H == 48)))
               && T_total >= cp_min_seq_len_for_shape(
                   H, N, is_varlen, cp_plain_chains(H, N, is_varlen))));
    return candidate;
}

CpPlan plan_cp_dispatch(
    int T_total, int H, int N, bool is_varlen,
    const CpConfig& config,
    const std::function<void(std::vector<int64_t>&,
                             std::vector<int64_t>&)>& fill) {
    CpPlan cp;
    const auto architecture = flashkda::host_runtime::current_architecture();
    if (!cp_dispatch_candidate(
            T_total, H, N, is_varlen, architecture, config))
        return cp;
    std::vector<int64_t> seq_len(N), tok_begin(N);
    fill(seq_len, tok_begin);
    const int64_t max_seq_len64 = *std::max_element(
        seq_len.begin(), seq_len.end());
    const int max_seq_len = int(std::min<int64_t>(
        max_seq_len64, std::numeric_limits<int>::max()));
    const CpConfig effective = effective_cp_config(
        architecture, max_seq_len, H, N, is_varlen, config);
    const int cu = cp_cu_count();
    return plan_cp(
        seq_len, tok_begin, T_total, H, is_varlen, cu, effective);
}

void note_cp_cache_d2h() {
    auto& state = cp_plan_cache_state();
    std::lock_guard<std::mutex> lock(state.mutex);
    ++state.d2h_reads;
}

std::vector<int64_t> resolve_raw_cu(
    int T_total, int N, bool is_varlen, const torch::Tensor& cu_t,
    const c10::optional<std::vector<int64_t>>& raw_cu_opt) {
    if (!is_varlen) return {0, int64_t(T_total)};
    if (raw_cu_opt.has_value()) {
        const auto& raw_cu = raw_cu_opt.value();
        TORCH_CHECK(
            raw_cu.size() == size_t(N + 1),
            "raw_cu_seqlens must have N+1 entries, got ", raw_cu.size(),
            " for N=", N);
        return raw_cu;
    }

    if (pla::sanity::enabled() && cu_t.is_cuda()) {
        const pla::sanity::Context sanity("flashkda CP planning", cu_t);
        sanity.check(sanity.values_enabled(),
                     "CUDA graph capture requires raw_cu_seqlens host metadata for CP planning");
    }
    note_cp_cache_d2h();
    auto cu_cpu = cu_t.to(torch::kCPU);
    std::vector<int64_t> raw_cu(size_t(N + 1));
    if (cu_cpu.dtype() == torch::kInt32) {
        const int32_t* p = cu_cpu.data_ptr<int32_t>();
        for (int i = 0; i <= N; ++i) raw_cu[size_t(i)] = p[i];
    } else {
        const int64_t* p = cu_cpu.data_ptr<int64_t>();
        for (int i = 0; i <= N; ++i) raw_cu[size_t(i)] = p[i];
    }
    return raw_cu;
}


// Private tc02/39-CU ownership bridge. Neither the planner key nor arithmetic changes.
bool cp_graph_owner_scope(const CpPlanKey& key) {
    return key.architecture == int(flashkda::host_runtime::PpuArchitecture::kTc02)
        && key.cu_count == 39;
}

bool cp_graph_capture_active(const c10::cuda::CUDAStream& stream) {
    hggcStreamCaptureStatus status{};
    unsigned long long capture_id = 0;
    hggcGraph_t graph{};
    const auto error = hggcStreamGetCaptureInfo(
        reinterpret_cast<hggcStream_t>(stream.stream()), &status,
        &capture_id, &graph, nullptr, nullptr, nullptr);
    TORCH_CHECK(error == hggcSuccess, "CP graph owner capture query failed: ", int(error));
    TORCH_CHECK(status == hggcStreamCaptureStatusNone
                || (status == hggcStreamCaptureStatusActive && graph && capture_id),
                "CP graph owner requires a valid active capture");
    return status == hggcStreamCaptureStatusActive;
}

void require_cp_plan_warmed_before_capture(
    const CpPlanKey& key, const c10::cuda::CUDAStream& stream) {
    TORCH_CHECK(!cp_graph_owner_scope(key) || !cp_graph_capture_active(stream),
                "CP graph owner requires this exact plan to be eagerly warmed "
                "in a nonzero-capacity cache before capture");
}

void complete_cp_plan_eager_upload(
    const std::shared_ptr<CachedCpPlan>& cached, const CpPlanKey& key) {
    if (!cp_graph_owner_scope(key)) return;
    // build_cached_cp_plan rejected a target capture miss before any H2D.
    // This cold eager synchronization is explicit and must be measured apart
    // from warm-cache runtime. Other architectures retain the original path.
    TORCH_CHECK(cached->ready_event, "CP eager upload completion requires its event");
    cached->ready_event->synchronize();
    cached->ready_complete = true;
}

std::shared_ptr<CachedCpPlan> finish_cp_plan(
    std::shared_ptr<CachedCpPlan> cached, const CpPlanKey& key,
    const c10::cuda::CUDAStream& stream) {
    if (!cached->plan.engage || !cp_graph_owner_scope(key)
        || !cp_graph_capture_active(stream)) return cached;
    TORCH_CHECK(int(stream.device_index()) == key.device
                && cached->seg_tbl_d.get_device() == key.device
                && cached->seq_seg_d.get_device() == key.device
                && (!cached->seg_bt_d.defined()
                    || cached->seg_bt_d.get_device() == key.device),
                "CP graph owner stream/table device mismatch");
    {
        std::lock_guard<std::mutex> lock(cached->stream_mutex);
        TORCH_CHECK(cached->ready_event,
                    "CP graph owner requires an eagerly warmed ready event");
        // Both external event.block and event.query are unsupported during
        // capture on this runtime. The eager factory established completion
        // once, before publishing the entry. Capture reads only this CPU flag.
        TORCH_CHECK(cached->ready_complete,
                    "CP graph owner requires eager warmup completion before capture");
    }
    // Raw handle and logical device come from the SAME typed CUDAStream.
    // Every capture attaches, including a repeated capture on an active stream.
    // Payload contains only C++ tensors/event/plan; no Python ownership enters it.
    pla_graph_owner_experiment::owner().retain_if_capturing(
        reinterpret_cast<hggcStream_t>(stream.stream()), int(stream.device_index()),
        key.device, cached);
    return cached;
}

py::dict cp_graph_owner_stats() {
    const auto s = pla_graph_owner_experiment::owner().stats();
    py::dict result;
    result["created"] = s.created; result["attached"] = s.attached;
    result["callbacks"] = s.callbacks; result["released"] = s.released;
    result["create_errors"] = s.create_errors; result["attach_errors"] = s.attach_errors;
    result["release_errors"] = s.release_errors; result["device_errors"] = s.device_errors;
    result["shutdown"] = s.shutdown;
    return result;
}

void activate_cached_cp_plan(
    const std::shared_ptr<CachedCpPlan>& cached,
    const c10::cuda::CUDAStream& stream, bool graph_owner_scope) {
    if (!cached->plan.engage || !cached->ready_event) return;
    // Capture must neither wait on an external event nor record a captured
    // wait as eager activation. finish_cp_plan checks completed readiness and
    // attaches the whole entry independently for every captured Graph.
    if (graph_owner_scope && cp_graph_capture_active(stream)) return;
    const CpStreamKey key{
        int(stream.device_index()), int64_t(stream.id())};
    std::lock_guard<std::mutex> lock(cached->stream_mutex);
    if (cached->active_streams.count(key)) return;

    // Event wait orders the descriptor uploads before a new consumer stream;
    // allocator stream recording keeps an evicted table alive until every
    // already-enqueued CP kernel on this stream has retired.
    cached->ready_event->block(stream);
    c10::cuda::CUDACachingAllocator::recordStream(
        cached->seg_tbl_d.storage().data_ptr(), stream);
    c10::cuda::CUDACachingAllocator::recordStream(
        cached->seq_seg_d.storage().data_ptr(), stream);
    if (cached->seg_bt_d.defined()) {
        c10::cuda::CUDACachingAllocator::recordStream(
            cached->seg_bt_d.storage().data_ptr(), stream);
    }
    cached->active_streams.insert(key);
}

std::shared_ptr<CachedCpPlan> build_cached_cp_plan(
    const CpPlanKey& key, const torch::Tensor& device_ref,
    const c10::cuda::CUDAStream& stream, bool retain_for_cache) {
    const int N = key.N;
    std::vector<int64_t> seq_len(static_cast<size_t>(N));
    std::vector<int64_t> tok_begin(static_cast<size_t>(N));
    for (int i = 0; i < N; ++i) {
        tok_begin[size_t(i)] = key.raw_cu[size_t(i)];
        seq_len[size_t(i)] =
            key.raw_cu[size_t(i + 1)] - key.raw_cu[size_t(i)];
    }

    auto cached = std::make_shared<CachedCpPlan>();
    cached->plan = plan_cp(
        seq_len, tok_begin, key.T_total, key.H, key.is_varlen,
        key.cu_count, key.config);
    if (!cached->plan.engage) return cached;
    require_cp_plan_warmed_before_capture(key, stream);

    auto opt_i32 = torch::TensorOptions().dtype(torch::kInt32);
    cached->seg_tbl_d = torch::from_blob(
        cached->plan.seg_tbl.data(),
        {int64_t(cached->plan.seg_tbl.size())}, opt_i32).to(device_ref.device());
    cached->seq_seg_d = torch::from_blob(
        cached->plan.seq_seg.data(),
        {int64_t(cached->plan.seq_seg.size())}, opt_i32).to(device_ref.device());
    int uploaded_tables = 2;
    if (cached->plan.bt64_align && !cached->plan.seg_bt.empty()) {
        cached->seg_bt_d = torch::from_blob(
            cached->plan.seg_bt.data(),
            {int64_t(cached->plan.seg_bt.size())},
            opt_i32).to(device_ref.device());
        ++uploaded_tables;
    }
    {
        auto& state = cp_plan_cache_state();
        std::lock_guard<std::mutex> lock(state.mutex);
        state.h2d_tables += uploaded_tables;
    }

    if (retain_for_cache) {
        cached->ready_event = std::make_shared<at::cuda::CUDAEvent>();
        cached->ready_event->record(stream);
        complete_cp_plan_eager_upload(cached, key);
        c10::cuda::CUDACachingAllocator::recordStream(
            cached->seg_tbl_d.storage().data_ptr(), stream);
        c10::cuda::CUDACachingAllocator::recordStream(
            cached->seq_seg_d.storage().data_ptr(), stream);
        if (cached->seg_bt_d.defined()) {
            c10::cuda::CUDACachingAllocator::recordStream(
                cached->seg_bt_d.storage().data_ptr(), stream);
        }
        cached->active_streams.insert({
            int(stream.device_index()), int64_t(stream.id())});
    }
    return cached;
}

std::shared_ptr<CachedCpPlan> get_or_build_cp_plan(int T_total, int H, int N, bool is_varlen, const torch::Tensor& cu_t,
                                                   const c10::optional<std::vector<int64_t>>& raw_cu_opt,
                                                   const torch::Tensor& device_ref, const c10::cuda::CUDAStream& stream,
                                                   const Tc02Schedule& schedule,
                                                   double lower_bound, bool use_measured_schedule = false,
                                                   int preferred_min_seg_tiles = 0) {
    const int device = device_ref.get_device();
    const auto architecture = flashkda::host_runtime::current_architecture();
    CpConfig requested = schedule.requested;
    if (use_measured_schedule)
        requested = tc02_measured_cp_config(requested, T_total, H, N, is_varlen,
                                          architecture, raw_cu_opt, lower_bound, schedule);
    if (preferred_min_seg_tiles) requested.min_seg_tiles = preferred_min_seg_tiles;
    if (!cp_dispatch_candidate(T_total, H, N, is_varlen, architecture, requested)) {
        return std::make_shared<CachedCpPlan>();
    }

    const std::vector<int64_t> raw_cu = resolve_raw_cu(
        T_total, N, is_varlen, cu_t, raw_cu_opt);
    int64_t max_seq_len64 = 0;
    for (int i = 0; i < N; ++i) {
        const int64_t length = raw_cu[size_t(i + 1)] - raw_cu[size_t(i)];
        max_seq_len64 = std::max(max_seq_len64, length);
    }
    const int max_seq_len = int(std::min<int64_t>(
        max_seq_len64, std::numeric_limits<int>::max()));
    CpConfig config = effective_cp_config(
        architecture, max_seq_len, H, N, is_varlen, requested);

    CpPlanKey key;
    key.device = device;
    key.architecture = int(architecture);
    key.cu_count = cp_cu_count();
    key.T_total = T_total;
    key.H = H;
    key.N = N;
    key.is_varlen = is_varlen;
    key.config = config;
    key.raw_cu = raw_cu;

    const int capacity = cp_plan_cache_capacity();
    auto& state = cp_plan_cache_state();
    if (capacity > 0) {
        std::shared_ptr<CachedCpPlan> hit;
        {
            std::lock_guard<std::mutex> lock(state.mutex);
            while (state.entries.size() > size_t(capacity)) {
                state.entries.pop_back();
                ++state.evictions;
            }
            for (size_t i = 0; i < state.entries.size(); ++i) {
                if (state.entries[i].key == key) {
                    ++state.hits;
                    CpPlanCacheEntry promoted = std::move(state.entries[i]);
                    state.entries.erase(state.entries.begin() + i);
                    state.entries.insert(
                        state.entries.begin(), std::move(promoted));
                    hit = state.entries.front().value;
                    break;
                }
            }
            if (!hit) ++state.misses;
        }
        if (hit) {
            activate_cached_cp_plan(hit, stream, cp_graph_owner_scope(key));
            return finish_cp_plan(hit, key, stream);
        }
    } else {
        std::lock_guard<std::mutex> lock(state.mutex);
        state.entries.clear();
        ++state.misses;
    }

    auto built = build_cached_cp_plan(
        key, device_ref, stream, capacity > 0);
    if (capacity == 0) return finish_cp_plan(built, key, stream);

    std::shared_ptr<CachedCpPlan> selected = built;
    {
        std::lock_guard<std::mutex> lock(state.mutex);
        // A second thread may have published the same complete plan while the
        // H2D upload ran outside the lock. Prefer the published entry.
        for (size_t i = 0; i < state.entries.size(); ++i) {
            if (state.entries[i].key == key) {
                selected = state.entries[i].value;
                CpPlanCacheEntry promoted = std::move(state.entries[i]);
                state.entries.erase(state.entries.begin() + i);
                state.entries.insert(
                    state.entries.begin(), std::move(promoted));
                break;
            }
        }
        if (selected == built) {
            state.entries.insert(
                state.entries.begin(), CpPlanCacheEntry{key, built});
            while (state.entries.size() > size_t(capacity)) {
                state.entries.pop_back();
                ++state.evictions;
            }
        }
    }
    if (selected != built)
        activate_cached_cp_plan(selected, stream, cp_graph_owner_scope(key));
    return finish_cp_plan(selected, key, stream);
}

void clear_cp_plan_cache() {
    auto& state = cp_plan_cache_state();
    std::lock_guard<std::mutex> lock(state.mutex);
    state.entries.clear();
    state.hits = state.misses = state.evictions = 0;
    state.d2h_reads = state.h2d_tables = 0;
}

py::dict cp_plan_cache_stats() {
    auto& state = cp_plan_cache_state();
    std::lock_guard<std::mutex> lock(state.mutex);
    py::dict d;
    d["capacity"] = cp_plan_cache_capacity();
    d["size"] = state.entries.size();
    d["hits"] = state.hits;
    d["misses"] = state.misses;
    d["evictions"] = state.evictions;
    d["d2h_reads"] = state.d2h_reads;
    d["h2d_tables"] = state.h2d_tables;
    return d;
}

// flashkda_prepare: Kernel 1. Inputs are the FLA-style [T_total,H,D] tensors
// (q,k,g bf16; q/k may carry a token stride over packed rows, g is contiguous),
// beta [T_total,H] bf16, A_log [H] f32, dt_bias [H,D] f32.
// Returns the 6 workspace tensors for validation against the torch reference.
std::vector<torch::Tensor> flashkda_prepare(
    torch::Tensor q, torch::Tensor k, torch::Tensor g, torch::Tensor beta,
    torch::Tensor A_log, torch::Tensor dt_bias,
    double scale, double lower_bound,
    c10::optional<torch::Tensor> cu_seqlens_opt) {
    if (pla::bypass::enabled()) {
        if (pla::instrument::show_params()) pla::instrument::dump_metadata("flashkda_prepare",
            {{"q", &q}, {"k", &k}, {"g", &g}, {"beta", &beta}, {"A_log", &A_log},
             {"dt_bias", &dt_bias}, {"cu_seqlens", cu_seqlens_opt.has_value() ? &cu_seqlens_opt.value() : nullptr}});
        const int64_t tiles = (q.size(0) + 15) / 16 +
            (cu_seqlens_opt.has_value() ? cu_seqlens_opt->numel() - 1 : 0);
        const int64_t nht = q.size(1) * tiles;
        auto options = q.options().dtype(torch::kBFloat16);
        return {pla::bypass::output({nht, 16, 128}, options),
                pla::bypass::output({nht, 16, 128}, options),
                pla::bypass::output({nht, 16, 128}, options),
                pla::bypass::output({nht, 128}, options.dtype(torch::kFloat32)),
                pla::bypass::output({nht, 16, 16}, options),
                pla::bypass::output({nht, 16, 16}, options)};
    }
    const pla::sanity::Context sanity("flashkda_prepare", q);
    TORCH_CHECK(q.is_cuda() && q.dtype() == torch::kBFloat16, "q bf16 CUDA");
    TORCH_CHECK(q.dim() == 3, "q must be [T_total,H,D]");
    // CUDA launch state belongs to q's device even when the caller has another
    // device selected. The scoped guard also restores the caller's selection.
    const c10::cuda::CUDAGuard device_guard(q.device());
    if (sanity)
        sanity_prepare_inputs(sanity, q, k, g, beta, A_log, dt_bias,
                              scale, lower_bound, cu_seqlens_opt);
    int T_total = q.size(0), H = q.size(1), Dd = q.size(2);
    TORCH_CHECK(Dd == 128, "D must be 128");
    constexpr int CHUNK = 16;
    const hggcStream_t stream = pla::current_stream();
    // Resolve the debug workspace ABI before allocating or launching work.
    // A cold capture must fail before attempting the probe's eager-only D2H.
    const bool kr_preswizzled = flashkda_kr_is_preswizzled(stream);

    bool is_varlen = cu_seqlens_opt.has_value();
    int N; const int32_t* cu = nullptr;
    torch::Tensor cu_t;
    int total_tiles;
    if (is_varlen) {
        cu_t = cu_seqlens_opt.value();
        TORCH_CHECK(cu_t.dtype() == torch::kInt32 || cu_t.dtype() == torch::kLong,
                    "cu_seqlens must be int32 or int64");
        if (cu_t.dtype() == torch::kLong) cu_t = cu_t.to(torch::kInt32);
        N = cu_t.numel() - 1;
        cu = cu_t.data_ptr<int32_t>();
        total_tiles = (T_total + CHUNK - 1) / CHUNK + N;   // upper bound
    } else {
        N = 1;
        total_tiles = (T_total + CHUNK - 1) / CHUNK;
    }

    // Consume the public [T_total,H] layout directly.  The kernels read only
    // one 16-element beta vector per chunk, so materializing a full transposed
    // copy costs more than the small strided reads on PPU1.5.
    TORCH_CHECK(beta.is_cuda() && beta.device() == q.device()
                    && beta.dtype() == torch::kBFloat16 && beta.dim() == 2
                    && beta.size(0) == T_total && beta.size(1) == H
                    && beta.stride(1) == 1 && beta.stride(0) >= H
                    && beta.stride(0) <= std::numeric_limits<int>::max(),
                "beta must be bf16 CUDA [T_total,H] contiguous in H");

    auto opt_bf16 = torch::TensorOptions().dtype(torch::kBFloat16).device(q.device());
    int64_t nht = int64_t(H) * total_tiles;
    // Per-slot byte images followed by upstream-compatible 128B-aligned prefix.
    auto ws_storage = torch::zeros(
        {nht * flashkda::WS_SLOT_UNITS + tile_prefix_units(N, is_varlen)},
        opt_bf16);
    auto ws = ws_storage.narrow(0, 0, nht * flashkda::WS_SLOT_UNITS)
                  .view({nht, flashkda::WS_SLOT_UNITS});

    float gate_scale = float(lower_bound * 1.4426950408889634);
    launch_flashkda_prepare(
        reinterpret_cast<const void*>(q.data_ptr<at::BFloat16>()),
        reinterpret_cast<const void*>(k.data_ptr<at::BFloat16>()),
        reinterpret_cast<const void*>(g.data_ptr<at::BFloat16>()),
        reinterpret_cast<const void*>(beta.data_ptr<at::BFloat16>()),
        A_log.data_ptr<float>(), dt_bias.data_ptr<float>(),
        float(scale), gate_scale, T_total, H, int(beta.stride(0)),
        flashkda::layout::token_stride(q), flashkda::layout::token_stride(k),
        N, total_tiles, cu, is_varlen,
        0, total_tiles, 0, H, nullptr,
        reinterpret_cast<void*>(ws.data_ptr<at::BFloat16>()),
        /*force_plain=*/false, /*cp_fma_front=*/false, /*fp16_kd_qd=*/false,
        flashkda::KrWorkspaceLayout::kNormalRaw,
        stream);

    // Reconstruct the six logical fields through the shared private ABI.
    auto ws_kd = ws.narrow(
        1, flashkda::WS_OFF_KD_U, flashkda::WS_KD_U)
        .reshape({nht, CHUNK, 128}).contiguous();
    auto ws_qd = ws.narrow(
        1, flashkda::WS_OFF_QD_U, flashkda::WS_KD_U)
        .reshape({nht, CHUNK, 128}).contiguous();
    auto kr_raw = ws.narrow(
        1, flashkda::WS_OFF_KR_U, flashkda::WS_KD_U).contiguous();
    auto ws_inv = ws.narrow(
        1, flashkda::WS_OFF_INV_U, flashkda::WS_INV_U)
        .reshape({nht, CHUNK, CHUNK}).contiguous();
    auto ws_mqk = ws.narrow(
        1, flashkda::WS_OFF_MQK_U, flashkda::WS_INV_U)
        .reshape({nht, CHUNK, CHUNK}).contiguous();
    auto ws_gt = ws.narrow(
        1, flashkda::WS_OFF_GT_U, flashkda::WS_GT_U)
        .contiguous().view(torch::kFloat32).reshape({nht, 128}).contiguous();

    torch::Tensor ws_kr;
    if (kr_preswizzled) {
        // Recover logical row-major from tc02's probe-verified
        // CUBE_H=16/CUBE_W=32 physical image.
        std::vector<int64_t> src_h(flashkda::WS_KD_U);
        for (int j = 0; j < flashkda::WS_KD_U; ++j) {
            int cube = j >> 9, local = j & 511, r = local >> 5, kk = local & 31;
            int shift = ((r >> 1) & 3) << 3;
            src_h[j] = int64_t(r * 128 + cube * 32 + (kk ^ shift));
        }
        auto src_idx = torch::from_blob(
            src_h.data(), {flashkda::WS_KD_U}, torch::kLong)
            .to(kr_raw.device());
        ws_kr = torch::empty_like(kr_raw);
        ws_kr.index_copy_(1, src_idx, kr_raw);
    } else {
        ws_kr = kr_raw;
    }
    ws_kr = ws_kr.reshape({nht, CHUNK, 128}).contiguous();

    return {ws_kd, ws_qd, ws_kr, ws_gt, ws_inv, ws_mqk};
}

// flashkda_fwd: full forward = prepare (Kernel1) + recurrence (Kernel2).
// Inputs FLA-style [T_total,H,D] (q,k,v,g bf16), beta [T_total,H] bf16,
// A_log [H] f32, dt_bias [H,D] f32.
//
// Out-params, matching upstream flash_kda.fwd: the caller owns `out` and the
// optional `final_state`, so the state dtype (bf16 or fp32) is the caller's
// choice and the final state is only computed when a tensor is supplied. The
// recurrence retains an FP32 master independently of the external storage dtype.
void validate_fwd_sanity(
    torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor g,
    torch::Tensor beta, torch::Tensor A_log, torch::Tensor dt_bias,
    torch::Tensor out,
    double scale, double lower_bound,
    c10::optional<torch::Tensor> initial_state_opt,
    c10::optional<torch::Tensor> final_state_opt,
    c10::optional<torch::Tensor> cu_seqlens_opt,
    c10::optional<torch::Tensor> state_indices_opt,
    c10::optional<std::vector<int64_t>> raw_cu_seqlens_opt) {
    const pla::sanity::Context sanity("flashkda_fwd", q);
    if (sanity) {
        sanity_prepare_inputs(sanity, q, k, g, beta, A_log, dt_bias,
                              scale, lower_bound, cu_seqlens_opt, raw_cu_seqlens_opt,
                              q.dim() == 3 && q.size(2) == 64 ? 64 : 128);
        sanity_v(sanity, q, v);
        sanity.tensor(out, "out");
        sanity.check(out.scalar_type() == torch::kBFloat16 && out.sizes() == v.sizes() &&
                         out.is_contiguous(),
                     "out must be contiguous bf16 [T,H,128] matching v");
        sanity.check(!sp::overlaps(out, v) && !sp::overlaps(out, beta),
                     "out must not overlap recurrence inputs v/beta");
        const int64_t N = cu_seqlens_opt.has_value() ? cu_seqlens_opt->numel() - 1 : 1;
        for (const auto& named :
             std::initializer_list<std::pair<const char*, c10::optional<torch::Tensor>>>{
                 {"initial_state", initial_state_opt}, {"final_state", final_state_opt}}) {
            if (!named.second.has_value()) continue;
            const auto& state = named.second.value();
            sanity.tensor(state, named.first);
            sanity.check(state.dim() == 4, named.first, " must have rank four");
            sanity.check(!sp::overlaps(state, out), named.first, " must not overlap out");
            if (state_indices_opt.has_value())
                sp::slots(sanity, state_indices_opt.value(), N, state.size(0),
                          "state_indices", final_state_opt.has_value());
        }
        if (initial_state_opt.has_value() && final_state_opt.has_value())
            sanity.check(!sp::overlaps(initial_state_opt.value(), final_state_opt.value()) ||
                             sp::same_view(initial_state_opt.value(), final_state_opt.value()),
                         "initial/final state may alias only as the exact same tensor view");
        if (final_state_opt.has_value())
            sanity.check(!sp::overlaps(final_state_opt.value(), v) &&
                             !sp::overlaps(final_state_opt.value(), beta),
                         "final_state must not overlap recurrence inputs v/beta");
    }
}

void flashkda_fwd_impl(
    torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor g,
    torch::Tensor beta, torch::Tensor A_log, torch::Tensor dt_bias,
    torch::Tensor out,
    double scale, double lower_bound,
    c10::optional<torch::Tensor> initial_state_opt,
    c10::optional<torch::Tensor> final_state_opt,
    c10::optional<torch::Tensor> cu_seqlens_opt,
    c10::optional<torch::Tensor> state_indices_opt,
    c10::optional<std::vector<int64_t>> raw_cu_seqlens_opt,
    const flashkda::ConditionedArguments* conditioned,
    const flashkda::TrackState* track = nullptr) {
    if (pla::bypass::enabled()) {
        const c10::cuda::OptionalCUDAGuard guard(q.is_cuda()
            ? c10::optional<c10::Device>(q.device()) : c10::nullopt);
        if (pla::instrument::show_params()) pla::instrument::dump_metadata("flashkda_fwd",
            {{"q", &q}, {"k", &k}, {"v", &v}, {"g", &g}, {"beta", &beta},
             {"A_log", &A_log}, {"dt_bias", &dt_bias}, {"out", &out},
             {"initial_state", initial_state_opt.has_value() ? &initial_state_opt.value() : nullptr},
             {"final_state", final_state_opt.has_value() ? &final_state_opt.value() : nullptr},
             {"cu_seqlens", cu_seqlens_opt.has_value() ? &cu_seqlens_opt.value() : nullptr},
             {"state_indices", state_indices_opt.has_value() ? &state_indices_opt.value() : nullptr}},
            "scale=" + std::to_string(scale) + " lower_bound=" + std::to_string(lower_bound));
        if (pla::instrument::show_params()) pla::instrument::dump_case(cu_seqlens_opt.has_value() ? cu_seqlens_opt->numel() - 1 : 1,
            q.size(0), q.size(2), v.size(2), q.size(1), v.size(1),
            get_dtype_string(q), true,
            cu_seqlens_opt.has_value() ? &cu_seqlens_opt.value() : nullptr,
            static_cast<float>(lower_bound), true);
        return;
    }
    TORCH_CHECK(q.is_cuda() && q.dtype() == torch::kBFloat16 && q.dim() == 3,
                "q bf16 CUDA [T,H,D]");
    const c10::cuda::CUDAGuard device_guard(q.device());
    if (!conditioned)
        validate_fwd_sanity(q,k,v,g,beta,A_log,dt_bias,out,scale,lower_bound,
                            initial_state_opt,final_state_opt,cu_seqlens_opt,
                            state_indices_opt,raw_cu_seqlens_opt);
    int T_total = q.size(0), H = q.size(1), Dd = q.size(2);
    TORCH_CHECK(Dd == 128 || (Dd == 64 && conditioned),
                "FlashKDA requires DK=128 or TC02 DK=64");
    constexpr int CHUNK = 16;

    bool is_varlen = cu_seqlens_opt.has_value();
    int N; const int32_t* cu = nullptr; torch::Tensor cu_t; int total_tiles;
    if (is_varlen) {
        cu_t = cu_seqlens_opt.value();
        TORCH_CHECK(cu_t.dtype() == torch::kInt32 || cu_t.dtype() == torch::kLong,
                    "cu_seqlens must be int32 or int64");
        if (cu_t.dtype() == torch::kLong) cu_t = cu_t.to(torch::kInt32);
        TORCH_CHECK(cu_t.is_cuda() && cu_t.device() == q.device() &&
                        cu_t.dtype() == torch::kInt32 && cu_t.dim() == 1 &&
                        cu_t.is_contiguous() && cu_t.numel() >= 2,
                    "cu_seqlens must be contiguous int32 CUDA [N+1] on q.device");
        N = cu_t.numel() - 1; cu = cu_t.data_ptr<int32_t>();
        total_tiles = (T_total + CHUNK - 1) / CHUNK + N;
    } else {
        N = 1; total_tiles = (T_total + CHUNK - 1) / CHUNK;
    }

    const pla::instrument::PrefillRange profile_range(
        N, T_total, Dd, 128, H, H, get_dtype_string(q), true,
        is_varlen ? &cu_t : nullptr, static_cast<float>(lower_bound));

    TORCH_CHECK(out.is_cuda() && out.dtype() == torch::kBFloat16,
                "out must be bf16 CUDA");
    TORCH_CHECK(out.is_contiguous(), "out must be contiguous");
    TORCH_CHECK(out.dim() == 3 && out.size(0) == T_total && out.size(1) == H &&
                    out.size(2) == 128,
                "out must be [T_total,H,128] matching v");

    // initial_state / final_state are caller-owned and may each be bf16 or fp32;
    // when both are given their dtypes must match (upstream contract). Neither
    // is made contiguous here on purpose: final_state is written through, so
    // silently substituting a compacted copy would discard the result.
    bool has_state_in = initial_state_opt.has_value();
    bool has_state_out = final_state_opt.has_value();
    bool indexed_state = state_indices_opt.has_value();
    bool state_is_fp32 = false;
    auto check_state = [&](torch::Tensor const& s, const char* name) {
        TORCH_CHECK(s.is_cuda() && s.device() == q.device(),
                    name, " must be CUDA on q.device");
        TORCH_CHECK(s.is_contiguous(), name, " must be contiguous");
        TORCH_CHECK(s.dtype() == torch::kBFloat16 || s.dtype() == torch::kFloat32,
                    name, " must be bf16 or fp32");
        TORCH_CHECK(s.dim() == 4
                        && (indexed_state ? s.size(0) >= 1 : s.size(0) == N) &&
                        s.size(1) == H &&
                        s.size(2) == 128 && s.size(3) == Dd,
                    name, indexed_state ? " must be [slots,H,128,DK]"
                                        : " must be [N,H,128,DK]");
        if (s.dtype() == torch::kFloat32) state_is_fp32 = true;
    };
    if (has_state_in) check_state(initial_state_opt.value(), "initial_state");
    if (has_state_out) check_state(final_state_opt.value(), "final_state");
    if (has_state_in && has_state_out) {
        TORCH_CHECK(initial_state_opt->dtype() == final_state_opt->dtype(),
                    "initial_state and final_state must have the same dtype");
    }
    const int32_t* state_indices = nullptr;
    torch::Tensor state_indices_t;
    if (indexed_state) {
        TORCH_CHECK(has_state_in || has_state_out,
                    "state_indices requires initial_state or final_state");
        state_indices_t = state_indices_opt.value();
        TORCH_CHECK(state_indices_t.is_cuda() && state_indices_t.device() == q.device()
                        && state_indices_t.dtype() == torch::kInt32
                        && state_indices_t.dim() == 1
                        && state_indices_t.numel() == N
                        && state_indices_t.is_contiguous(),
                    "state_indices must be contiguous int32 CUDA [N] on q.device");
        // Serving owns the cache allocator and guarantees that indices are in
        // range and unique within the batch. Keep this hot path device-only:
        // a D2H validation would serialize every prefill launch.
        state_indices = state_indices_t.data_ptr<int32_t>();
    }

    TORCH_CHECK(beta.is_cuda() && beta.device() == q.device()
                    && beta.dtype() == torch::kBFloat16 && beta.dim() == 2
                    && beta.size(0) == T_total && beta.size(1) == H
                    && beta.stride(1) == 1 && beta.stride(0) >= H
                    && beta.stride(0) <= std::numeric_limits<int>::max(),
                "beta must be bf16 CUDA [T_total,H] contiguous in H");
    // Serving already owns a trusted Host copy of cu_seqlens. It lets the
    // common exact-length path skip the padding kernel without a D2H read.
    // Standalone callers without that metadata use a lightweight device check;
    // either way, padding logic never inflates the prepare-kernel ABI/resources.
    auto zero_padded_output = [&](hggcStream_t output_stream) {
        if (!is_varlen) return;
        int valid_tokens = -1;
        bool launch_padding = true;
        if (raw_cu_seqlens_opt.has_value()) {
            const auto& raw_cu = raw_cu_seqlens_opt.value();
            TORCH_CHECK(
                raw_cu.size() == size_t(N + 1),
                "raw_cu_seqlens must have N+1 entries, got ", raw_cu.size(),
                " for N=", N);
            const int64_t endpoint = raw_cu.back();
            launch_padding = endpoint >= 0 && endpoint < T_total;
            if (launch_padding) valid_tokens = int(endpoint);
        }
        if (launch_padding) {
            launch_flashkda_zero_padded_output_tail(
                reinterpret_cast<void*>(out.data_ptr<at::BFloat16>()),
                T_total, H, N, cu, valid_tokens, output_stream);
        }
    };
    // DK=64 shares the public layout and cache contract, with a smaller
    // workspace and a separate dispatch before any square-state kernels.
    if (Dd == 64) {
        const char* dim64_repair_env = std::getenv("PLA_FLASHKDA_TC02_DIM64_REPAIR");
        const bool enable_dim64_repair =
            dim64_repair_env && std::string_view(dim64_repair_env) == "1";
        const int tiles = flashkda::dim64_tile_count(T_total, N);
        const auto bytes = q.options().dtype(torch::kByte);
        auto workspace = torch::empty(
            {int64_t(flashkda::dim64_workspace_bytes(T_total, H, N))}, bytes);
        const auto stream = pla::current_stream(q.get_device());
        zero_padded_output(stream);
        const int error = flashkda::launch_dim64(
            *conditioned, stream, workspace.data_ptr(), tiles, nullptr, enable_dim64_repair);
        TORCH_CHECK(error == int(hggcSuccess), "FlashKDA DK=64 launch failed: ", error);
        return;
    }
    if (!track && conditioned && (T_total <= flashkda::KDA_DIRECT_MAX_TOKENS || conditioned->force_direct)) {
        const hggcStream_t direct_stream = pla::current_stream(q.get_device());
        torch::Tensor protected_initial;
        const float* protected_ptr = nullptr;
        if (conditioned->force_direct && conditioned->initial_state) {
            protected_initial = torch::empty({int64_t(N) * H * 128 * 128}, q.options().dtype(torch::kFloat));
            flashkda::launch_conditioned_preserve(*conditioned, protected_initial.data_ptr<float>(), direct_stream);
            protected_ptr = protected_initial.data_ptr<float>();
        }
        zero_padded_output(direct_stream);
        flashkda::launch_conditioned_direct(*conditioned, false, direct_stream, nullptr, protected_ptr);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return;
    }
    auto opt_bf16 = torch::TensorOptions().dtype(torch::kBFloat16).device(q.device());
    int64_t nht = int64_t(H) * total_tiles;
    // Per-slot byte images followed by upstream-compatible 128B-aligned prefix.
    auto ws_storage = torch::empty(
        {nht * flashkda::WS_SLOT_UNITS + tile_prefix_units(N, is_varlen)},
        opt_bf16);
    auto ws = ws_storage.narrow(0, 0, nht * flashkda::WS_SLOT_UNITS)
                  .view({nht, flashkda::WS_SLOT_UNITS});

    // The caller's BF16/FP32 state buffers are consumed and produced directly.
    // The resident master remains FP32 independently of external state storage;
    // conversion happens only for the elements owned by each CTA. Indexed
    // serving pools therefore avoid gather/scatter and full-pool dtype staging.
    const void* init_ptr = nullptr;
    if (has_state_in) {
        init_ptr = state_is_fp32
            ? reinterpret_cast<const void*>(initial_state_opt->data_ptr<float>())
            : reinterpret_cast<const void*>(initial_state_opt->data_ptr<at::BFloat16>());
    }
    void* final_ptr = nullptr;
    if (has_state_out) {
        final_ptr = state_is_fp32
            ? reinterpret_cast<void*>(final_state_opt->data_ptr<float>())
            : reinterpret_cast<void*>(final_state_opt->data_ptr<at::BFloat16>());
    }

    float gate_scale = float(lower_bound * 1.4426950408889634);
    const auto torch_stream = c10::cuda::getCurrentCUDAStream(q.get_device());
    const hggcStream_t stream = pla::current_stream(q.get_device());

    zero_padded_output(stream);

    if (track) {
        TORCH_INTERNAL_ASSERT(conditioned);
        // Keep conditioned checkpoint repair parallel across value rows and
        // time windows. Boundary checks verify resident carries; weak decay
        // and mismatches retain FP64 repair.
        int64_t longest = T_total / N;
        if (raw_cu_seqlens_opt) {
            const auto& offsets = *raw_cu_seqlens_opt;
            longest = 0;
            for (size_t i = 1; i < offsets.size(); ++i)
                longest = std::max(longest, offsets[i] - offsets[i - 1]);
        }
        torch::Tensor repair_flags;
        // Capture the external state before any in-place final-state writes.
        const int32_t* prefix = launch_flashkda_bf16_prepare(
            q.data_ptr(), k.data_ptr(), g.data_ptr(), beta.data_ptr(), A_log.data_ptr<float>(),
            dt_bias.data_ptr<float>(), float(scale), gate_scale, T_total, H, N, total_tiles, int(beta.stride(0)),
            flashkda::layout::token_stride(q), flashkda::layout::token_stride(k), cu, ws.data_ptr(), nullptr, stream,
            false, nullptr, true, nullptr, conditioned, has_state_in && state_is_fp32,
            /*repair_finite_inverse=*/true, /*repair_fp32_prefix=*/true);
        repair_flags = torch::empty({int64_t(N) * H}, q.options().dtype(torch::kInt32));
        // Export chunk zero and scan flags once per request/head. Local repair
        // prepares flagged tiles only. Block MMA prepares the entire head.
        flashkda::launch_conditioned_workspace_snapshot(
            *conditioned, ws.data_ptr(), total_tiles, repair_flags.data_ptr<int32_t>(), nullptr, stream, *track, true);
        int rows = 32;
        if (longest > flashkda::KDA_DIRECT_MAX_TOKENS) {
            const int units = cp_cu_count();
            rows = 128;
            while (rows > 16 && int64_t(N) * H * 128 < int64_t(rows) * units) rows /= 2;
        }
        flashkda::MmaRepairPartitions partitions;
        torch::Tensor partition_states, partition_metadata;
        if (longest >= 8192 && cp_env_int("PLA_FLASHKDA_CP", 1) != 0 &&
            flashkda::conditioned_mma_enabled(*conditioned)) {
            int count = 1;
            const int units = cp_cu_count();
            // Two waves of full-value CTAs shorten the dependency chain. Keep
            // each segment longer than its bounded FP32 warmup; no size table.
            while (int64_t(count) * N * H < 4LL * units && count <= longest / 1024)
                count *= 2;
            const int64_t segments = int64_t(count) * N;
            const int64_t states = segments * H * 128 * 128;
            const int64_t metadata = 2 * (segments + 1) + segments * H + int64_t(N) * H + segments;
            if (count > 1 && (3 * states + metadata) * sizeof(float) <= CP_MAX_AUX_BYTES) {
                partition_states = torch::empty({3 * states}, q.options().dtype(torch::kFloat));
                partition_metadata = torch::empty({metadata}, q.options().dtype(torch::kInt32));
                partitions.count = count;
                partitions.state = partition_states.data_ptr<float>();
                partitions.initial = partitions.state + states;
                partitions.track = partitions.initial + states;
                partitions.cu = partition_metadata.data_ptr<int32_t>();
                partitions.prefix = partitions.cu + segments + 1;
                partitions.flags = partitions.prefix + segments + 1;
                partitions.fallback = partitions.flags + segments * H;
                partitions.track_idx = partitions.fallback + int64_t(N) * H;
            }
        }
        launch_flashkda_tracked_serial(*conditioned, ws.data_ptr(), total_tiles, prefix, *track, stream,
                                       repair_flags.data_ptr<int32_t>(), rows, partitions);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return;
    }

    auto separate_outputs = [&](bool allow_inplace_state = false) {
        bool separate = true;
        const torch::Tensor* inputs[] = {&q, &k, &v, &g, &beta, &A_log, &dt_bias,
                                         &cu_t, &state_indices_t};
        for (const auto* input : inputs) {
            if (!input->defined()) continue;
            separate &= !sp::overlaps(out, *input);
            if (has_state_out) separate &= !sp::overlaps(*final_state_opt, *input);
        }
        if (has_state_in) separate &= !sp::overlaps(out, *initial_state_opt);
        if (has_state_out) separate &= !sp::overlaps(out, *final_state_opt);
        if (has_state_in && has_state_out)
            separate &= (allow_inplace_state && sp::same_view(*initial_state_opt, *final_state_opt))
                || !sp::overlaps(*initial_state_opt, *final_state_opt);
        return separate;
    };

    // ---- CP plan -----------------------------------------------------------
    // Trusted Host offsets let serving reuse a value-keyed plan across every
    // layer without synchronising cu_seqlens back to the CPU.  The first miss
    // builds and uploads both descriptor tables before K1; subsequent hits
    // only establish stream ordering/lifetime on a newly seen stream.
    const Tc02Schedule schedule;
    const bool small_stateful_grid =
        ((H == 4 && N == 1) || (N == 2 && (H == 4 || H == 6)))
        && T_total >= 896 && T_total <= 4096 && conditioned && !conditioned->value_guard
        && lower_bound == -5.0 && is_varlen && raw_cu_seqlens_opt
        && raw_cu_seqlens_opt->size() == size_t(N + 1)
        && raw_cu_seqlens_opt->front() == 0 && raw_cu_seqlens_opt->back() == T_total
        && indexed_state && state_is_fp32 && has_state_in && has_state_out
        && separate_outputs(/*allow_inplace_state=*/true)
        && flashkda::host_runtime::current_architecture()
            == flashkda::host_runtime::PpuArchitecture::kTc02
        && schedule.uses_measured_defaults();
    bool split_two_requests = false;
    if (small_stateful_grid && N == 2 && T_total <= 1920) {
        const int64_t first = (*raw_cu_seqlens_opt)[1], second = T_total - first;
        const int64_t longest = std::max(first, second);
        split_two_requests = std::min(first, second) >= 112 && longest >= 768 && longest <= 1536;
    }
    // Short CP spans expose more parallel segments on low-head single requests.
    const int cp_min_tiles = small_stateful_grid && N == 1 && T_total >= 2048 ? 24 : 0;
    auto cp_cached = get_or_build_cp_plan(T_total, H, N, is_varlen, cu_t, raw_cu_seqlens_opt, q, torch_stream,
                              schedule, lower_bound,
                              indexed_state && state_is_fp32 && has_state_in && has_state_out && q.is_contiguous() &&
                                  k.is_contiguous() && v.is_contiguous() && g.is_contiguous() && beta.is_contiguous(),
                              cp_min_tiles);
    const CpPlan& cp = cp_cached->plan;
    const torch::Tensor& seg_tbl_d = cp_cached->seg_tbl_d;
    const torch::Tensor& seq_seg_d = cp_cached->seq_seg_d;
    const torch::Tensor& seg_bt_d = cp_cached->seg_bt_d;
    flashkda::KrWorkspaceLayout kr_layout =
        select_kr_workspace_layout(T_total, H, N, total_tiles, is_varlen, cp);
    const bool fp16_state = cp.engage && !flashkda::host_runtime::current_device_is_tc01() &&
                            cp_env_int("PLA_FLASHKDA_CP_STATE_FP16", 0) != 0;
    const int64_t q_stride = flashkda::layout::token_stride(q);
    const int64_t k_stride = flashkda::layout::token_stride(k);
    const int64_t v_stride = flashkda::layout::token_stride(v);
    auto launch_prepare_range = [&](int tile_offset, int tile_count, int head_offset, int head_count, int* ready,
                                    hggcStream_t target_stream) {
        launch_flashkda_prepare(reinterpret_cast<const void*>(q.data_ptr<at::BFloat16>()),
                                reinterpret_cast<const void*>(k.data_ptr<at::BFloat16>()),
                                reinterpret_cast<const void*>(g.data_ptr<at::BFloat16>()),
                                reinterpret_cast<const void*>(beta.data_ptr<at::BFloat16>()), A_log.data_ptr<float>(),
                                dt_bias.data_ptr<float>(), float(scale), gate_scale, T_total, H, int(beta.stride(0)),
                                q_stride, k_stride, N, total_tiles, cu, is_varlen, tile_offset, tile_count, head_offset,
                                head_count, ready, reinterpret_cast<void*>(ws.data_ptr<at::BFloat16>()),
                                /*force_plain=*/cp.engage,
                                /*cp_fma_front=*/cp.fma_front,
                                /*fp16_kd_qd=*/fp16_state, kr_layout, target_stream,
                                conditioned && conditioned->value_guard ? conditioned->v : nullptr, cp.short_k1_lb8,
                                conditioned != nullptr);
    };

    // A rejected launch (over-budget smem, bad grid) would otherwise be silent
    // and leave `out` holding whatever the caching allocator last put there,
    // which can look exactly like a correct result.  Fail loudly instead.  The
    // BT64 stages throw from their own launchers; the reused CH16 pre_scan and
    // merge passes rely on this check.
    auto cp_check = [&](const char* pass) {
        hggcError_t e = hggcPeekAtLastError();
        TORCH_CHECK(e == hggcSuccess, "flashkdapro CP ", pass,
                    " launch failed: ", hggcGetErrorString(e),
                    " (n_seg=", cp.n_seg, " H=", H, " bv=", cp.bv, ")");
    };

    bool bt64_ready = use_tc01_bt64_candidate(
        T_total, H, N, is_varlen, cp, kr_layout);
    const int64_t total_bt64 =
        (int64_t(T_total) + flashkda::BT64_CHUNK - 1)
            / flashkda::BT64_CHUNK + N;
    torch::Tensor bt_ws, bt_x, bt_h;
    if (bt64_ready) {
        // Only catch allocation failures; kernel errors must propagate explicitly and must not fall back with a partial state.
        try {
            bt_ws = torch::empty(
                {total_bt64, H, flashkda::BT64_WS_SLOT_UNITS}, opt_bf16);
            bt_x = torch::empty({T_total, H, 128}, opt_bf16);
            bt_h = torch::empty({total_bt64, H, 128, 128}, opt_bf16);
        } catch (const c10::OutOfMemoryError&) {
            bt_ws = torch::Tensor();
            bt_x = torch::Tensor();
            bt_h = torch::Tensor();
            bt64_ready = false;
        }
    }

    // Raw FP32 consumers use the same rounded BF16 fields, but require
    // the established Kr permutation. Keep their FP32 state recurrence;
    // only the producer and its private shared-memory layout are replaced.
    const bool padded_raw =
        !fp16_state && !cp.fma_front && !flashkda::host_runtime::current_device_is_tc01() &&
        kr_layout == flashkda::KrWorkspaceLayout::kNormalRaw && !(conditioned && conditioned->value_guard);
    torch::Tensor conditioned_flags, conditioned_state, deferred_final, value_flags;
    bool aggregate_prepared_flags = padded_raw && conditioned
        && !conditioned->value_guard && !conditioned->preserve_initial;
    // The ordinary serial grid's wave budget bounds fused classification
    // work per request, without a separate launch. Larger requests retain the independently scheduled classifier.
    bool repair_in_serial = padded_raw && !cp.engage && !bt64_ready && conditioned &&
                            !conditioned->value_guard && (raw_cu_seqlens_opt || !is_varlen);
    // Retain the established 64-C16 amortization floor for long small grids.
    const bool long_serial_grid = N > 1 && 2 * int64_t(N) * H <= cp_cu_count()
        && int64_t(T_total) >= int64_t(N) * CHUNK * 64;
    if (repair_in_serial) {
        // A single logical request has no batch prefix or precision queue.
        // Multi-request grids retain their bounded fused-classification work.
        // A small grid can reuse the serial flag scan for long requests too:
        // four value slices per head keep its work within two CU waves.
        if (N > 1 && !long_serial_grid) {
            constexpr int wave_tokens = 16 * (flashkda::KDA_SERIAL_SCAN_ROWS / 16 + 2);
            if (raw_cu_seqlens_opt) {
                const auto& offsets = *raw_cu_seqlens_opt;
                for (int i = 0; i < N; ++i)
                    repair_in_serial &= offsets[i + 1] - offsets[i] <= wave_tokens;
            } else repair_in_serial &= T_total <= wave_tokens;
        }
        repair_in_serial &= separate_outputs(/*allow_inplace_state=*/true);
    }
    // Only enable the block kernels when the grid amortizes their launches.
    const bool block_repair = conditioned && !conditioned->value_guard &&
        flashkda::conditioned_mma_enabled(*conditioned, repair_in_serial && long_serial_grid ? 0 : 2);
    // Serial value slices load their own initial rows before publishing them.
    // Exact in-place state therefore needs neither a snapshot nor post-repair.
    aggregate_prepared_flags |= repair_in_serial;
    const bool nonempty = (!is_varlen && T_total > 0) || (raw_cu_seqlens_opt &&
        std::adjacent_find(raw_cu_seqlens_opt->begin(), raw_cu_seqlens_opt->end(),
            [](int64_t first, int64_t next) { return first >= next; }) == raw_cu_seqlens_opt->end());
    const bool snapshot_in_classify = padded_raw && conditioned
        && conditioned->preserve_initial && !conditioned->value_guard && !repair_in_serial && nonempty;
    if (aggregate_prepared_flags || snapshot_in_classify)
        conditioned_flags = torch::empty({N, H}, q.options().dtype(torch::kInt));
    if (snapshot_in_classify)
        conditioned_state = torch::empty({int64_t(N) * H * 128 * 128}, q.options().dtype(torch::kFloat));
    if (repair_in_serial) kr_layout = flashkda::KrWorkspaceLayout::kRowMajorRaw;
    auto repair_args = conditioned ? *conditioned : flashkda::ConditionedArguments{};
    repair_args.nonempty = nonempty;
    if (block_repair) {
        repair_args.deferred_repair = repair_in_serial ? flashkda::DeferredRepair::Local
                                                       : flashkda::DeferredRepair::WholeHead;
    }
    torch::Tensor prepared_keys, prepared_conditions;
    const int32_t* prepared_tile_prefix = nullptr;
    if (padded_raw) {
        // Resolved serial conditions consume normalized keys inside K1.
        prepared_keys = torch::empty({repair_in_serial ? int64_t(0) : nht, 256}, opt_bf16);
        prepared_conditions = torch::empty({nht}, q.options().dtype(torch::kInt));
        const char* inverse_repair = std::getenv("PLA_FLASHKDA_TC02_INVERSE_REPAIR");
        const char* prefix_repair = std::getenv("PLA_FLASHKDA_TC02_PREFIX_REPAIR");
        prepared_tile_prefix = launch_flashkda_bf16_prepare(
            q.data_ptr(), k.data_ptr(), g.data_ptr(), beta.data_ptr(), A_log.data_ptr<float>(),
            dt_bias.data_ptr<float>(), float(scale), gate_scale, T_total, H, N, total_tiles, int(beta.stride(0)),
            q_stride, k_stride, cu, ws.data_ptr(), prepared_keys.data_ptr(), stream,
            kr_layout == flashkda::KrWorkspaceLayout::kNormalRaw,
            aggregate_prepared_flags || snapshot_in_classify ? conditioned_flags.data_ptr<int32_t>() : nullptr,
            repair_in_serial || snapshot_in_classify, prepared_conditions.data_ptr<int32_t>(),
            repair_in_serial ? &repair_args : nullptr, conditioned && has_state_in && state_is_fp32,
            inverse_repair && std::string_view(inverse_repair) == "1",
            prefix_repair && std::string_view(prefix_repair) == "1");
        if (snapshot_in_classify)
            flashkda::launch_conditioned_classify_prepared(repair_args, ws.data_ptr(), prepared_keys.data_ptr(),
                total_tiles, conditioned_flags.data_ptr<int32_t>(), prepared_conditions.data_ptr<int32_t>(),
                conditioned_state.data_ptr<float>(), stream);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
        launch_prepare_range(0, total_tiles, 0, H, nullptr, stream);
    }

    const int32_t* final_indices = state_indices;
    if (conditioned) {
        if (!conditioned_flags.defined())
            conditioned_flags = torch::empty({N, H}, q.options().dtype(torch::kInt));
        if (conditioned->value_guard) {
            conditioned_state = torch::empty({int64_t(N) * H * 65}, q.options().dtype(torch::kFloat));
            repair_args.value_scales = conditioned_state.data_ptr<float>();
            value_flags = torch::empty({N,H,32}, q.options().dtype(torch::kInt));
            repair_args.value_flags = value_flags.data_ptr<int32_t>();
            if (has_state_out) {
                repair_args.fast_state = final_ptr;
                if (conditioned->preserve_initial) {
                    deferred_final = torch::empty({N,H,128,128}, q.options().dtype(
                        state_is_fp32 ? torch::kFloat : torch::kBFloat16));
                    final_ptr = deferred_final.data_ptr();
                    final_indices = nullptr;
                    repair_args.fast_state = final_ptr;
                    repair_args.publish_fast_state = true;
                }
            }
        } else if (!conditioned_state.defined()) {
            conditioned_state = torch::empty(
                {conditioned->initial_state && !aggregate_prepared_flags ? int64_t(N) * H * 128 * 128 : 0},
                q.options().dtype(torch::kFloat));
        }
        // Repair already supports reading an unchanged original state directly.
        // Aliased/in-place state retains the established pre-write snapshot.
        if (!aggregate_prepared_flags && !snapshot_in_classify) {
            flashkda::launch_conditioned_workspace_snapshot(
                repair_args, ws.data_ptr(), total_tiles,
                conditioned_flags.data_ptr<int32_t>(), conditioned_state.data_ptr<float>(), stream,
                {}, block_repair, block_repair);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
    }
    if (block_repair) repair_args.repair_counts = conditioned_flags.data_ptr<int32_t>();
    auto finish_conditioned = [&] {
        if (conditioned && (!repair_in_serial || block_repair)) {
            const float *initial_snapshot = aggregate_prepared_flags
                ? nullptr : conditioned_state.data_ptr<float>();
            static constexpr int64_t measured_offsets[] =
                {0, 5963, 13826, 22400, 32230, 32768};
            const bool repair_cache = !repair_args.value_guard && !repair_args.fla_normalization
                && !cp.engage && lower_bound == -5.0 && H == 48 && N == 5 && T_total == 32768
                && raw_cu_seqlens_opt && raw_cu_seqlens_opt->size() == 6
                && std::equal(raw_cu_seqlens_opt->begin(), raw_cu_seqlens_opt->end(), measured_offsets)
                && cp_env_int("PLA_FLASHKDA_TC02_REPAIR_CACHE", 1) != 0
                && flashkda::host_runtime::current_architecture()
                       == flashkda::host_runtime::PpuArchitecture::kTc02
                && cp_cu_count() == 39;
            if (block_repair) {
                flashkda::launch_conditioned_mma_snapshot(repair_args, ws.data_ptr(), total_tiles,
                    conditioned_flags.data_ptr<int32_t>(), stream, true);
                flashkda::launch_conditioned_mma_recurrence(repair_args, ws.data_ptr(), total_tiles,
                    prepared_tile_prefix, conditioned_flags.data_ptr<int32_t>(), initial_snapshot, stream);
                if (!repair_in_serial)
                    flashkda::launch_conditioned_repair(repair_args, conditioned_flags.data_ptr<int32_t>(),
                        initial_snapshot, stream, cp.has_short_sequences);
            } else if (repair_cache) {
                auto workspace = torch::empty({flashkda::conditioned_cache_bytes(T_total)},
                                              q.options().dtype(torch::kUInt8));
                flashkda::launch_conditioned_repair_cached(
                    repair_args, conditioned_flags.data_ptr<int32_t>(), initial_snapshot,
                    workspace.data_ptr(), T_total, stream);
            } else {
                flashkda::launch_conditioned_repair(
                    repair_args, conditioned_flags.data_ptr<int32_t>(),
                    repair_args.value_guard ? nullptr : initial_snapshot, stream, cp.has_short_sequences);
            }
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
    };

    if (repair_in_serial) {
        launch_flashkda_fp32_serial(out.data_ptr(), v.data_ptr(), v_stride, ws.data_ptr(), init_ptr, final_ptr, state_indices, final_indices,
            state_is_fp32, T_total, H, N, total_tiles, cu, prepared_tile_prefix, repair_args, stream);
        finish_conditioned();
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return;
    }

    // ---- BT64xCP composed pipeline ---------------------------------------
    // cp.bt64_align only engages inside the tc01 H8/N1 AUTO window under the
    // PLA_FLASHKDA_TC01_BT64_CP opt-in, so this branch is the GLM batch=1
    // long-sequence shape by construction.  The CH16 pre_scan/merge passes
    // are reused unchanged; only the serial stage switches from the CH16
    // segment recurrence to the BT64 segment recurrence, and the BT64
    // parallel front/back stages keep their original order around it.
    const bool bt64_cp = bt64_ready && cp.engage && cp.bt64_align
        && !cp.seg_bt.empty() && seg_bt_d.defined();
    if (bt64_cp) {
        // chain_state/carries follow the plain CP branch: an allocation
        // failure propagates instead of falling back with a partial state.
        auto chain_state = torch::empty({2, cp.n_seg, H, 128, 128}, opt_bf16);
        auto carries = torch::empty({cp.n_seg, H, 128, 128}, opt_bf16);
        if (cp_env_int("PLA_FLASHKDA_CP_VERBOSE", 0)) {
            fprintf(stderr,
                    "[flashkdapro] BT64xCP engaged: T=%d H=%d N=%d n_seg=%d bv=%d\n",
                    T_total, H, N, cp.n_seg, cp.bv);
        }

        launch_flashkda_bt64_cp_front_tc01(
            reinterpret_cast<const void*>(v.data_ptr<at::BFloat16>()), v_stride,
            reinterpret_cast<const void*>(ws.data_ptr<at::BFloat16>()),
            reinterpret_cast<void*>(bt_ws.data_ptr<at::BFloat16>()),
            reinterpret_cast<void*>(bt_h.data_ptr<at::BFloat16>()),
            T_total, H, N, total_tiles, int(total_bt64), cu, kr_layout,
            stream);

        launch_flashkda_cp_prescan(
            reinterpret_cast<const void*>(v.data_ptr<at::BFloat16>()), v_stride,
            reinterpret_cast<const void*>(beta.data_ptr<at::BFloat16>()),
            reinterpret_cast<const void*>(ws.data_ptr<at::BFloat16>()),
            reinterpret_cast<void*>(chain_state.data_ptr<at::BFloat16>()),
            /*fp16_state=*/false,
            T_total, H, cp.n_seg, total_tiles,
            seg_tbl_d.data_ptr<int32_t>(), cp.bv, stream, cp.automatic_nt256);
        cp_check("pre_scan");

        (cp.automatic_short_merge ? launch_flashkda_cp_merge_short_auto
                                  : launch_flashkda_cp_merge)(
            reinterpret_cast<const void*>(chain_state.data_ptr<at::BFloat16>()),
            init_ptr,
            reinterpret_cast<void*>(carries.data_ptr<at::BFloat16>()),
            /*fp16_state=*/false,
            state_indices, state_is_fp32,
            seq_seg_d.data_ptr<int32_t>(), H, N, cp.n_seg, stream);
        cp_check("merge");

        launch_flashkda_bt64_cp_segment_tc01(
            reinterpret_cast<const void*>(ws.data_ptr<at::BFloat16>()),
            reinterpret_cast<const void*>(bt_ws.data_ptr<at::BFloat16>()),
            reinterpret_cast<void*>(bt_x.data_ptr<at::BFloat16>()),
            reinterpret_cast<void*>(bt_h.data_ptr<at::BFloat16>()),
            reinterpret_cast<const void*>(carries.data_ptr<at::BFloat16>()),
            final_ptr, final_indices, state_is_fp32,
            T_total, H, total_tiles, int(total_bt64),
            seg_bt_d.data_ptr<int32_t>(), cp.n_seg, has_state_out, stream);

        launch_flashkda_bt64_cp_back_tc01(
            reinterpret_cast<void*>(out.data_ptr<at::BFloat16>()),
            reinterpret_cast<const void*>(ws.data_ptr<at::BFloat16>()),
            reinterpret_cast<void*>(bt_ws.data_ptr<at::BFloat16>()),
            reinterpret_cast<const void*>(bt_x.data_ptr<at::BFloat16>()),
            reinterpret_cast<const void*>(bt_h.data_ptr<at::BFloat16>()),
            T_total, H, N, total_tiles, int(total_bt64), cu, stream);
        finish_conditioned();
        return;
    }

    if (bt64_ready) {
        launch_flashkda_bt64_prefill_tc01(
            reinterpret_cast<void*>(out.data_ptr<at::BFloat16>()),
            reinterpret_cast<const void*>(v.data_ptr<at::BFloat16>()), v_stride,
            reinterpret_cast<const void*>(ws.data_ptr<at::BFloat16>()),
            reinterpret_cast<void*>(bt_ws.data_ptr<at::BFloat16>()),
            reinterpret_cast<void*>(bt_x.data_ptr<at::BFloat16>()),
            reinterpret_cast<void*>(bt_h.data_ptr<at::BFloat16>()),
            init_ptr, final_ptr, state_indices, final_indices,
            state_is_fp32, state_is_fp32,
            T_total, H, N, total_tiles, int(total_bt64), cu,
            has_state_in, has_state_out, kr_layout, stream);
        finish_conditioned();
        return;
    }

    if (!cp.engage) {
        int preferred_dv = split_two_requests ? 16 : 0;
        int preferred_dk = split_two_requests ? 4 : 0;
        if (conditioned && lower_bound == -5.0 && raw_cu_seqlens_opt &&
            raw_cu_seqlens_opt->size() == size_t(N + 1) &&
            flashkda::host_runtime::current_architecture() ==
                flashkda::host_runtime::PpuArchitecture::kTc02 && cp_cu_count() == 39) {
            if (H == 8 && N == 3 && indexed_state && state_is_fp32 &&
                has_state_in && has_state_out && !conditioned->value_guard &&
                schedule.uses_measured_defaults() && separate_outputs(/*allow_inplace_state=*/true)) {
                const auto& offsets = *raw_cu_seqlens_opt;
                const int64_t first_end = offsets[1], second_end = offsets[2];
                if (offsets.front() == 0 && offsets.back() == T_total &&
                    first_end > 0 && second_end > first_end && second_end < T_total) {
                    const auto longest = std::max({first_end, second_end - first_end,
                                                   int64_t(T_total) - second_end});
                    // A dominant long request leaves only 32 BV32 CTAs on 39 CUs.
                    // Split the value lanes without changing its DK reduction.
                    if (longest >= 24576 && longest < 32768 && 4 * longest >= 3LL * T_total) {
                        preferred_dv = 16;
                        preferred_dk = 1;
                    }
                }
            }
            struct ValueSplitShape { int heads, batch, tokens, offsets[6]; };
            static constexpr ValueSplitShape known[] = {
                {16, 1, 508, {0, 508}},
                {32, 2, 920, {0, 121, 920}},
                {32, 2, 1041, {0, 242, 1041}},
                {32, 2, 1874, {0, 436, 1874}},
                {12, 3, 3224, {0, 218, 1656, 3224}},
                {16, 2, 1874, {0, 436, 1874}},
                {48, 5, 32768, {0, 5963, 13826, 22400, 32230, 32768}},
            };
            for (const auto& shape : known) {
                if (H == shape.heads && N == shape.batch && T_total == shape.tokens &&
                    std::equal(raw_cu_seqlens_opt->begin(), raw_cu_seqlens_opt->end(), shape.offsets)) {
                    preferred_dv = 32;
                    break;
                }
            }
        }
        launch_flashkda_recurrence(
            reinterpret_cast<void*>(out.data_ptr<at::BFloat16>()),
            reinterpret_cast<const void*>(v.data_ptr<at::BFloat16>()), v_stride,
            reinterpret_cast<const void*>(beta.data_ptr<at::BFloat16>()),
            reinterpret_cast<const void*>(ws.data_ptr<at::BFloat16>()),
            init_ptr, final_ptr,
            state_indices, final_indices, state_is_fp32, state_is_fp32,
            T_total, H, N, total_tiles, cu, is_varlen, has_state_in,
            has_state_out, kr_layout, stream, preferred_dv, preferred_dk);
        finish_conditioned();
        return;
    }

    // ---- CP: pre_scan -> merge -> segment ----------------------------------
    // chain_state holds both affine parts of every non-final segment; the merge
    // composes them into one carry per segment; the segment pass is then an
    // ordinary with-state recurrence over n_seg independent chains.  chain_state
    // is torch::empty on purpose: pre_scan skips each sequence's last segment
    // (it has no consumer) and the merge never reads those slots.
    auto opt_cp_state = fp16_state
        ? opt_bf16.dtype(torch::kFloat16) : opt_bf16;
    auto chain_state = torch::empty({2, cp.n_seg, H, 128, 128}, opt_cp_state);

    if (cp_env_int("PLA_FLASHKDA_CP_VERBOSE", 0)) {
        fprintf(stderr, "[flashkdapro] CP engaged: T=%d H=%d N=%d n_seg=%d bv=%d\n",
                T_total, H, N, cp.n_seg, cp.bv);
    }

    torch::Tensor zero_slices;

    auto carries = torch::empty({cp.n_seg, H, 128, 128}, opt_cp_state);

    const bool use_zero_flags = !fp16_state && cp.automatic_short_merge && cp.bv == 64;
    if (use_zero_flags) {
        zero_slices = torch::empty({cp.n_seg, H, 2}, q.options().dtype(torch::kInt));
        launch_flashkda_cp_prescan_zero_flags(v.data_ptr(), beta.data_ptr(), ws.data_ptr(), chain_state.data_ptr(),
                                              zero_slices.data_ptr<int32_t>(), T_total, H, cp.n_seg, total_tiles,
                                              seg_tbl_d.data_ptr<int32_t>(), stream);
        cp_check("pre_scan");
        launch_flashkda_cp_merge_zero_flags(chain_state.data_ptr(), init_ptr, carries.data_ptr(), state_indices,
                                            state_is_fp32, seq_seg_d.data_ptr<int32_t>(),
                                            zero_slices.data_ptr<int32_t>(), H, N, cp.n_seg, stream);
    } else {
        launch_flashkda_cp_prescan(
            reinterpret_cast<const void*>(v.data_ptr<at::BFloat16>()), v_stride,
            reinterpret_cast<const void*>(beta.data_ptr<at::BFloat16>()),
            reinterpret_cast<const void*>(ws.data_ptr<at::BFloat16>()),
            chain_state.data_ptr(), fp16_state,
            T_total, H, cp.n_seg, total_tiles,
            seg_tbl_d.data_ptr<int32_t>(), cp.bv, stream, cp.automatic_nt256);
        cp_check("pre_scan");

        (cp.automatic_short_merge ? launch_flashkda_cp_merge_short_auto
                                      : launch_flashkda_cp_merge)(
            chain_state.data_ptr(), init_ptr, carries.data_ptr(), fp16_state,
            state_indices, state_is_fp32,
            seq_seg_d.data_ptr<int32_t>(), H, N, cp.n_seg, stream);
    }
    cp_check("merge");

    const int segment_bv = use_zero_flags && ((H == 8 && T_total == 1768) || (H == 16 && T_total == 1017))
        ? 32 : cp.bv;
    launch_flashkda_cp_segment(
        reinterpret_cast<void*>(out.data_ptr<at::BFloat16>()),
        reinterpret_cast<const void*>(v.data_ptr<at::BFloat16>()), v_stride,
        reinterpret_cast<const void*>(beta.data_ptr<at::BFloat16>()),
        reinterpret_cast<const void*>(ws.data_ptr<at::BFloat16>()),
        carries.data_ptr(), fp16_state, final_ptr,
        final_indices, state_is_fp32,
        T_total, H, cp.n_seg, total_tiles,
        seg_tbl_d.data_ptr<int32_t>(), segment_bv, stream, cp.automatic_nt256);
    cp_check("segment");
    finish_conditioned();

}

flashkda::ConditionedArguments conditioned_arguments(
    torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor g,
    torch::Tensor beta, torch::Tensor a_log, torch::Tensor dt_bias,
    torch::Tensor out, double scale, double lower_bound,
    c10::optional<torch::Tensor> initial, c10::optional<torch::Tensor> final,
    c10::optional<torch::Tensor> cu, c10::optional<torch::Tensor> indices,
    bool fla_normalization) {
    TORCH_CHECK(q.is_cuda() && q.dim() == 3 && (q.size(2) == 128 || q.size(2) == 64),
                "q must be CUDA [T,H,DK], DK=128 or 64");
    const auto device = q.device();
    const int64_t t = q.size(0), h = q.size(1), dk = q.size(2);
    TORCH_CHECK(t <= INT32_MAX && h > 0 && h <= INT32_MAX, "invalid KDA dimensions");
    for (const auto* x : {&q, &k, &v})
        TORCH_CHECK(x->device() == device && x->scalar_type() == torch::kBFloat16 &&
                    flashkda::layout::qkv_native(*x) && x->size(0) == t && x->size(1) == h &&
                    x->size(2) == (x == &v ? 128 : dk),
                    "q/k/v must have packed BF16 head rows with matching T and H, DV=128");
    for (const auto* x : {&g, &out})
        TORCH_CHECK(x->device() == device && x->scalar_type() == torch::kBFloat16 &&
                    x->is_contiguous() && x->sizes() == (x == &out ? v.sizes() : q.sizes()),
                    "g/out must be contiguous BF16 matching q/v respectively");
    TORCH_CHECK(beta.device() == device && beta.scalar_type() == torch::kBFloat16 &&
                beta.dim() == 2 && beta.size(0) == t && beta.size(1) == h &&
                beta.stride(1) == 1 && beta.stride(0) >= h && beta.stride(0) <= INT32_MAX,
                "beta must be BF16 [T,H] with contiguous heads");
    TORCH_CHECK(a_log.device() == device && a_log.scalar_type() == torch::kFloat &&
                a_log.is_contiguous() && a_log.dim() == 1 && a_log.size(0) == h,
                "A_log must be contiguous FP32 [H]");
    TORCH_CHECK(dt_bias.device() == device && dt_bias.scalar_type() == torch::kFloat &&
                dt_bias.is_contiguous() && dt_bias.dim() == 2 &&
                dt_bias.size(0) == h && dt_bias.size(1) == dk,
                "dt_bias must be contiguous FP32 [H,DK]");
    int64_t n = 1;
    if (cu) {
        TORCH_CHECK(cu->device() == device && cu->scalar_type() == torch::kInt &&
                    cu->is_contiguous() && cu->dim() == 1 && cu->numel() >= 2,
                    "cu_seqlens must be contiguous int32 [N+1]");
        n = cu->numel() - 1;
    }
    if (dk == 64) {
        TORCH_CHECK(cp_cu_count() == 39 && (h == 4 || h == 8 || h == 16 || h == 32 || h == 64) &&
                        n >= 1 && t > 0 && (t + 15 * n) / 16 <= INT32_MAX,
                    "DK=64 requires 39-CU TC02, H=4/8/16/32/64, positive N and T");
        TORCH_CHECK(lower_bound == -5.0 && std::isfinite(static_cast<float>(scale)),
                    "DK=64 requires lower_bound=-5 and a finite FP32 scale");
    }
    TORCH_CHECK(n * h <= INT32_MAX / 32, "conditioned KDA task count overflows int32");
    if (indices) TORCH_CHECK((initial || final) && indices->device() == device &&
        indices->scalar_type() == torch::kInt && indices->is_contiguous() &&
        indices->dim() == 1 && indices->numel() == n,
        "state_indices must be contiguous int32 [N] with a state buffer");
    for (const auto* state : {&initial, &final}) if (*state) {
        const auto& x = state->value();
        TORCH_CHECK(x.device() == device && x.is_contiguous() && x.dim() == 4 &&
                    (x.scalar_type() == torch::kFloat || x.scalar_type() == torch::kBFloat16) &&
                    x.size(0) > 0 && (indices || x.size(0) == n) &&
                    x.size(0) <= INT32_MAX && x.size(1) == h &&
                    x.size(2) == 128 && x.size(3) == dk,
                    "state must be contiguous BF16/FP32 [slots,H,128,DK]");
    }
    TORCH_CHECK(!initial || !final || initial->scalar_type() == final->scalar_type(),
                "initial_state and final_state must have the same dtype");
    flashkda::ConditionedArguments a{};
    a.q = q.data_ptr(); a.k = k.data_ptr(); a.v = v.data_ptr(); a.g = g.data_ptr();
    a.beta = beta.data_ptr(); a.a_log = a_log.data_ptr<float>();
    a.dt_bias = dt_bias.data_ptr<float>(); a.out = out.data_ptr();
    a.initial_state = initial ? initial->data_ptr() : nullptr;
    a.final_state = final ? final->data_ptr() : nullptr;
    a.cu = cu ? cu->data_ptr<int32_t>() : nullptr;
    a.indices = indices ? indices->data_ptr<int32_t>() : nullptr;
    a.tokens = int(t); a.heads = int(h); a.sequences = int(n);
    a.beta_stride = int(beta.stride(0));
    a.initial_slots = initial ? int(initial->size(0)) : 0;
    a.final_slots = final ? int(final->size(0)) : 0;
    // DK=64 retains a float carry even for calls without external state.
    a.state_fp32 = dk == 64 || (initial ? initial->scalar_type() == torch::kFloat
                                        : final && final->scalar_type() == torch::kFloat);
    a.q_stride = flashkda::layout::token_stride(q);
    a.k_stride = flashkda::layout::token_stride(k);
    a.v_stride = flashkda::layout::token_stride(v);
    a.scale = scale; a.lower_bound = lower_bound;
    a.fla_normalization = fla_normalization;
    a.value_guard = cp_env_int("PLA_FLASHKDA_VALUE_GUARD", 0) != 0;
    if (initial) {
        namespace sp = pla::sanity::prefill;
        const bool output_alias = sp::overlaps(*initial, out);
        const bool state_alias = final && sp::overlaps(*initial, *final);
        a.preserve_initial = output_alias || state_alias;
        a.force_direct = output_alias || (state_alias && !sp::same_view(*initial, *final));
    }
    return a;
}

// Public entry: dense inputs/states reach flashkda_fwd_impl untouched; other
// strided views are staged first and a staged final state is published after
// the last kernel on the same stream.
void flashkda_fwd(
    torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor g,
    torch::Tensor beta, torch::Tensor A_log, torch::Tensor dt_bias,
    torch::Tensor out,
    double scale, double lower_bound,
    c10::optional<torch::Tensor> initial_state_opt,
    c10::optional<torch::Tensor> final_state_opt,
    c10::optional<torch::Tensor> cu_seqlens_opt,
    c10::optional<torch::Tensor> state_indices_opt,
    c10::optional<std::vector<int64_t>> raw_cu_seqlens_opt,
    c10::optional<torch::Tensor> track_state_opt,
    c10::optional<torch::Tensor> track_chunk_idx_opt) {
    TORCH_CHECK(track_state_opt.has_value() == track_chunk_idx_opt.has_value(),
                "track_state and track_chunk_idx must be supplied together");
    if (pla::bypass::enabled() || !q.is_cuda()) {
        flashkda_fwd_impl(
            std::move(q), std::move(k), std::move(v), std::move(g), std::move(beta),
            std::move(A_log), std::move(dt_bias), std::move(out), scale, lower_bound,
            std::move(initial_state_opt), std::move(final_state_opt),
            std::move(cu_seqlens_opt), std::move(state_indices_opt),
            std::move(raw_cu_seqlens_opt), nullptr);
        return;
    }
    const c10::cuda::CUDAGuard device_guard(q.device());
    torch::Tensor initial = initial_state_opt.value_or(torch::Tensor());
    torch::Tensor final = final_state_opt.value_or(torch::Tensor());
    torch::Tensor indices = state_indices_opt.value_or(torch::Tensor());
    const torch::Tensor cu = cu_seqlens_opt.value_or(torch::Tensor());
    const bool dim64 = q.dim() == 3 && q.size(2) == 64;
    if (dim64) {
        TORCH_CHECK(!track_state_opt, "DK=64 does not support state tracking");
        for (const auto* state : {&initial, &final})
            TORCH_CHECK(!state->defined() || state->scalar_type() == torch::kFloat,
                        "DK=64 requires FP32 states");
    }
    c10::optional<flashkda::TrackState> track;
    if (track_state_opt) {
        TORCH_CHECK(flashkda::host_runtime::current_architecture() ==
                    flashkda::host_runtime::PpuArchitecture::kTc02,
                    "state tracking requires TC02");
        const auto& state = *track_state_opt;
        const auto& chunk = *track_chunk_idx_opt;
        const int64_t n = cu.defined() && cu.dim() == 1 ? cu.numel() - 1 : 1;
        TORCH_CHECK(q.dim() == 3 && state.is_cuda() && state.device() == q.device() &&
                    state.scalar_type() == torch::kFloat && state.is_contiguous() &&
                    reinterpret_cast<uintptr_t>(state.data_ptr()) % 16 == 0 &&
                    state.dim() == 4 && state.size(0) == n && state.size(1) == q.size(1) &&
                    state.size(2) == 128 && state.size(3) == 128,
                    "track_state must be 16B-aligned contiguous FP32 [N,H,128,128] on q.device");
        TORCH_CHECK(chunk.is_cuda() && chunk.device() == q.device() &&
                    (chunk.scalar_type() == torch::kInt || chunk.scalar_type() == torch::kLong) &&
                    chunk.is_contiguous() && chunk.dim() == 1 && chunk.numel() == n,
                    "track_chunk_idx must be contiguous int32/int64 [N] on q.device");
        TORCH_CHECK(!sp::overlaps(chunk, out) && (!final.defined() || !sp::overlaps(chunk, final)),
                    "track_chunk_idx must not overlap writable output or state");
        const torch::Tensor* arguments[] = {&q, &k, &v, &g, &beta, &A_log, &dt_bias, &out,
                                            &initial, &final, &cu, &indices, &chunk};
        for (const auto* x : arguments)
            TORCH_CHECK(!x->defined() || !sp::overlaps(state, *x), "track_state must not overlap any other argument");
        track = flashkda::TrackState{state.data_ptr<float>(), chunk.data_ptr(),
                                    chunk.scalar_type() == torch::kLong};
    }
    flashkda::layout::check_aliases({&q, &k, &v, &g, &beta, &A_log, &dt_bias},
                                  out, initial, final);
    const auto stream = c10::cuda::getCurrentCUDAStream(q.get_device());
    flashkda::layout::record_tensors(
        {&q, &k, &v, &g, &beta, &A_log, &dt_bias, &out, &initial, &final, &cu, &indices}, stream);
    if (track) flashkda::layout::record_tensors({&*track_state_opt, &*track_chunk_idx_opt}, stream);
    flashkda::layout::stage_inputs(q, k, v, g, beta, A_log, dt_bias);
    // Contiguous offset views may not meet the serial kernel's uint4 stores.
    // Preserve padding that the recurrence intentionally leaves untouched.
    torch::Tensor output_target;
    if (out.is_contiguous() && !flashkda::layout::dense(out, 16)) {
        output_target = out;
        out = out.clone(at::MemoryFormat::Contiguous);
    }
    flashkda::layout::StateStage staged;
    const bool mixed = initial.defined() && final.defined() &&
        initial.scalar_type() != final.scalar_type();
    if (mixed && flashkda::host_runtime::current_architecture() ==
            flashkda::host_runtime::PpuArchitecture::kTc02) {
        // Only mixed storage needs conversion. Gather/scatter the touched rows,
        // leaving the rest of an indexed cache (including NaN payloads) intact.
        for (const auto* state : {&initial, &final})
            TORCH_CHECK(state->device() == q.device() && state->dim() == 4 &&
                (state->scalar_type() == torch::kFloat || state->scalar_type() == torch::kBFloat16),
                "state must be BF16/FP32 [slots,H,128,128] on q.device");
        staged.target = final;
        auto sizes = final.sizes().vec();
        if (indices.defined()) {
            TORCH_CHECK(indices.device() == q.device() && indices.scalar_type() == torch::kInt &&
                        indices.dim() == 1 && indices.is_contiguous(),
                        "state_indices must be contiguous int32 [N] on q.device");
            staged.index = indices.to(torch::kLong);
            initial = initial.index_select(0, staged.index);
            sizes[0] = indices.numel();
        }
        // BF16 expansion is exact; FP32 inputs are never rounded to BF16.
        initial = initial.to(torch::kFloat).contiguous();
        staged.scratch = torch::empty(sizes, final.options().dtype(torch::kFloat));
        final = staged.scratch;
        indices = torch::Tensor();
        staged.active = true;
    } else staged = flashkda::layout::stage_states("flashkda_fwd", initial, final, indices, out);
    if (staged.active) {
        auto optional = [](const torch::Tensor& x) {
            return x.defined() ? c10::optional<torch::Tensor>(x) : c10::nullopt;
        };
        initial_state_opt = optional(initial);
        final_state_opt = optional(final);
        state_indices_opt = optional(indices);
    }
    // The tc02 repair reads the original token-strided activations and a snapshot
    // of the live state. The public storage and staging checks above apply
    // before either kernel path can modify the caller's buffers.
    c10::optional<flashkda::ConditionedArguments> conditioned;
    if (flashkda::host_runtime::current_architecture() ==
            flashkda::host_runtime::PpuArchitecture::kTc02) {
        const bool original_repair = track || (lower_bound == -5.0 && cp_cu_count() == 39 &&
        (!cu_seqlens_opt || (cu_seqlens_opt->scalar_type() == torch::kInt &&
        raw_cu_seqlens_opt && raw_cu_seqlens_opt->size() >= 2 &&
        raw_cu_seqlens_opt->size() == static_cast<size_t>(cu_seqlens_opt->numel()) &&
        raw_cu_seqlens_opt->front() == 0 && raw_cu_seqlens_opt->back() == q.size(0))));
        validate_fwd_sanity(q, k, v, g, beta, A_log, dt_bias, out, scale, lower_bound,
                            initial_state_opt, final_state_opt, cu_seqlens_opt,
                            state_indices_opt, raw_cu_seqlens_opt);
        // Both the recurrence and the repair consume these indices after writes.
        auto preserve_metadata = [&](c10::optional<torch::Tensor>& metadata) {
            if (metadata && (flashkda::layout::same_storage(*metadata, out) ||
                             flashkda::layout::same_storage(*metadata, final)))
                metadata = metadata->clone();
        };
        preserve_metadata(cu_seqlens_opt);
        preserve_metadata(state_indices_opt);
        conditioned = conditioned_arguments(q, k, v, g, beta, A_log, dt_bias, out,
            scale, lower_bound, initial_state_opt, final_state_opt, cu_seqlens_opt,
            state_indices_opt, /*fla_normalization=*/false);
        if (!dim64 && !original_repair && !flashkda::conditioned_mma_enabled(*conditioned, 2))
            conditioned.reset();
    }
    flashkda_fwd_impl(
        std::move(q), std::move(k), std::move(v), std::move(g), std::move(beta),
        std::move(A_log), std::move(dt_bias), out, scale, lower_bound,
        std::move(initial_state_opt), std::move(final_state_opt),
        std::move(cu_seqlens_opt), std::move(state_indices_opt),
        std::move(raw_cu_seqlens_opt), conditioned ? &*conditioned : nullptr,
        track ? &*track : nullptr);
    if (mixed && staged.active) staged.scratch = staged.scratch.to(staged.target.scalar_type());
    staged.publish();
    if (output_target.defined()) output_target.copy_(out);
}

// Fused split-(qk, v) causal_conv1d (W=4, no bias, SiLU) + TC02 DK=64 prepare + scan.
void flashkda_conv_fwd(
    torch::Tensor qk_raw, torch::Tensor v_raw,
    torch::Tensor conv_weight, torch::Tensor conv_pool,
    c10::optional<torch::Tensor> has_initial_state_opt,
    torch::Tensor g, torch::Tensor beta,
    torch::Tensor A_log, torch::Tensor dt_bias,
    torch::Tensor out,
    double scale, double lower_bound,
    c10::optional<torch::Tensor> initial_state_opt,
    c10::optional<torch::Tensor> final_state_opt,
    c10::optional<torch::Tensor> cu_seqlens_opt,
    c10::optional<torch::Tensor> state_indices_opt,
    c10::optional<std::vector<int64_t>> raw_cu_seqlens_opt) {
    if (pla::bypass::enabled()) {
        const c10::cuda::OptionalCUDAGuard guard(g.is_cuda()
            ? c10::optional<c10::Device>(g.device()) : c10::nullopt);
        if (pla::instrument::show_params()) pla::instrument::dump_metadata("flashkda_conv_fwd",
            {{"qk_raw", &qk_raw}, {"v_raw", &v_raw},
             {"conv_weight", &conv_weight}, {"conv_pool", &conv_pool},
             {"has_initial_state", has_initial_state_opt.has_value() ? &has_initial_state_opt.value() : nullptr},
             {"g", &g}, {"beta", &beta}, {"A_log", &A_log}, {"dt_bias", &dt_bias}, {"out", &out},
             {"initial_state", initial_state_opt.has_value() ? &initial_state_opt.value() : nullptr},
             {"final_state", final_state_opt.has_value() ? &final_state_opt.value() : nullptr},
             {"cu_seqlens", cu_seqlens_opt.has_value() ? &cu_seqlens_opt.value() : nullptr},
             {"state_indices", state_indices_opt.has_value() ? &state_indices_opt.value() : nullptr}},
            "scale=" + std::to_string(scale) + " lower_bound=" + std::to_string(lower_bound));
        if (pla::instrument::show_params()) pla::instrument::dump_case(
            cu_seqlens_opt.has_value() ? cu_seqlens_opt->numel() - 1 : 1,
            g.size(0), 64, 128, g.size(1), g.size(1),
            get_dtype_string(g), true,
            cu_seqlens_opt.has_value() ? &cu_seqlens_opt.value() : nullptr,
            static_cast<float>(lower_bound), true);
        return;
    }

    TORCH_CHECK(g.is_cuda() && g.scalar_type() == torch::kBFloat16 && g.dim() == 3 && g.size(2) == 64,
                "g must be bf16 CUDA [T, H, 64]");
    const c10::cuda::CUDAGuard device_guard(g.device());
    TORCH_CHECK(flashkda::host_runtime::current_architecture() ==
                flashkda::host_runtime::PpuArchitecture::kTc02 && cp_cu_count() == 39,
                "flashkda_conv_fwd requires 39-CU TC02");
    TORCH_CHECK(lower_bound == -5.0 && std::isfinite(static_cast<float>(scale)),
                "flashkda_conv_fwd requires lower_bound == -5.0 and a finite FP32 scale");
    const char* dim64_repair_env = std::getenv("PLA_FLASHKDA_TC02_DIM64_REPAIR");
    TORCH_CHECK(!(dim64_repair_env && std::string_view(dim64_repair_env) == "1"),
                "flashkda_conv_fwd does not support PLA_FLASHKDA_TC02_DIM64_REPAIR=1");

    const int64_t T64 = g.size(0);
    const int64_t H64 = g.size(1);
    TORCH_CHECK(T64 > 0, "flashkda_conv_fwd requires positive T");
    TORCH_CHECK(H64 == 4 || H64 == 8 || H64 == 16 || H64 == 32 || H64 == 64,
                "flashkda_conv_fwd requires H in {4, 8, 16, 32, 64}, got ", H64);
    const int H = int(H64);
    const auto device = g.device();

    TORCH_CHECK(qk_raw.is_cuda() && qk_raw.device() == device
                    && qk_raw.scalar_type() == torch::kBFloat16 && qk_raw.dim() == 2
                    && qk_raw.size(0) == T64 && qk_raw.size(1) == 2 * H64 * 64
                    && qk_raw.stride(1) == 1,
                "qk_raw must be bf16 CUDA [T, 2*H*64] with stride(1)==1 on g.device");
    TORCH_CHECK(v_raw.is_cuda() && v_raw.device() == device
                    && v_raw.scalar_type() == torch::kBFloat16 && v_raw.dim() == 2
                    && v_raw.size(0) == T64 && v_raw.size(1) == H64 * 128
                    && v_raw.stride(1) == 1,
                "v_raw must be bf16 CUDA [T, H*128] with stride(1)==1 on g.device");
    TORCH_CHECK(conv_weight.is_cuda() && conv_weight.device() == device
                    && conv_weight.scalar_type() == torch::kFloat32 && conv_weight.dim() == 2
                    && conv_weight.size(0) == H64 * 256 && conv_weight.size(1) == 4,
                "conv_weight must be fp32 CUDA [H*256, 4] on g.device");
    TORCH_CHECK(conv_pool.is_cuda() && conv_pool.device() == device
                    && conv_pool.scalar_type() == torch::kBFloat16 && conv_pool.dim() == 3
                    && conv_pool.size(0) > 0 && conv_pool.size(0) <= INT32_MAX
                    && conv_pool.size(1) == 3 && conv_pool.size(2) == H64 * 256
                    && conv_pool.stride(2) == 1 && conv_pool.stride(1) >= H64 * 256
                    && (conv_pool.size(0) <= 1 || conv_pool.stride(0) >= 2 * conv_pool.stride(1) + H64 * 256),
                "conv_pool must be non-overlapping bf16 CUDA [slots, 3, H*256] with stride(2)==1 on g.device");
    TORCH_CHECK(beta.is_cuda() && beta.device() == device
                    && beta.scalar_type() == torch::kBFloat16 && beta.dim() == 2
                    && beta.size(0) == T64 && beta.size(1) == H64,
                "beta must be bf16 CUDA [T, H] on g.device");
    TORCH_CHECK(A_log.is_cuda() && A_log.device() == device
                    && (A_log.scalar_type() == torch::kFloat32 || A_log.scalar_type() == torch::kBFloat16)
                    && A_log.numel() == H64,
                "A_log must be CUDA [H] (fp32/bf16) on g.device");
    TORCH_CHECK(dt_bias.is_cuda() && dt_bias.device() == device
                    && (dt_bias.scalar_type() == torch::kFloat32 || dt_bias.scalar_type() == torch::kBFloat16)
                    && dt_bias.numel() == H64 * 64,
                "dt_bias must be CUDA [H, 64] (fp32/bf16) on g.device");
    TORCH_CHECK(out.is_cuda() && out.device() == device
                    && out.scalar_type() == torch::kBFloat16 && out.is_contiguous()
                    && out.dim() == 3 && out.size(0) == T64 && out.size(1) == H64 && out.size(2) == 128,
                "out must be contiguous bf16 CUDA [T, H, 128] on g.device");

    torch::Tensor initial = initial_state_opt.value_or(torch::Tensor());
    torch::Tensor final_s = final_state_opt.value_or(torch::Tensor());
    torch::Tensor indices = state_indices_opt.value_or(torch::Tensor());
    torch::Tensor cu_t = cu_seqlens_opt.value_or(torch::Tensor());
    torch::Tensor has_init_t = has_initial_state_opt.value_or(torch::Tensor());

    const bool is_varlen = cu_t.defined();
    int64_t N64 = 1;
    if (is_varlen) {
        TORCH_CHECK(cu_t.is_cuda() && cu_t.device() == device
                        && (cu_t.scalar_type() == torch::kInt32 || cu_t.scalar_type() == torch::kLong)
                        && cu_t.dim() == 1 && cu_t.numel() >= 2,
                    "cu_seqlens must be int32/int64 CUDA [N+1] on g.device");
        N64 = cu_t.numel() - 1;
    }
    TORCH_CHECK(N64 >= 1 && (T64 + 15 * N64) / 16 <= INT32_MAX && N64 * H64 <= INT32_MAX / 32,
                "flashkda_conv_fwd batch/token geometry overflows int32");
    const int T = int(T64);
    const int N = int(N64);

    if (has_init_t.defined()) {
        TORCH_CHECK(has_init_t.is_cuda() && has_init_t.device() == device
                        && has_init_t.scalar_type() == torch::kBool && has_init_t.dim() == 1
                        && has_init_t.numel() >= N64,
                    "has_initial_state must be bool CUDA [N] on g.device");
    }

    const bool indexed_state = indices.defined();
    if (indexed_state) {
        TORCH_CHECK(indices.is_cuda() && indices.device() == device
                        && indices.scalar_type() == torch::kInt32 && indices.dim() == 1
                        && indices.numel() == N64,
                    "state_indices must be int32 CUDA [N] on g.device");
    } else {
        TORCH_CHECK(conv_pool.size(0) >= N64,
                    "conv_pool must have at least N slots when state_indices is not provided");
    }

    for (const auto* st : {&initial, &final_s}) {
        if (st->defined()) {
            TORCH_CHECK(st->is_cuda() && st->device() == device
                            && st->scalar_type() == torch::kFloat32
                            && st->dim() == 4 && st->size(0) > 0 && st->size(0) <= INT32_MAX
                            && (indexed_state || st->size(0) == N64)
                            && st->size(1) == H64 && st->size(2) == 128 && st->size(3) == 64,
                        "DK=64 fused conv states must be fp32 CUDA [slots/N, H, 128, 64] on g.device");
        }
    }
    if (final_s.defined()) {
        auto is_non_overlapping = [](const torch::Tensor& t) {
            // Fast path: standard non-interleaved strided/permuted/padded views.
            std::vector<std::pair<int64_t, int64_t>> dims;
            dims.reserve(t.dim());
            for (int64_t d = 0; d < t.dim(); ++d) {
                const int64_t sz = t.size(d);
                if (sz <= 1) continue;
                const int64_t st = t.stride(d);
                if (st == 0 || st == std::numeric_limits<int64_t>::min()) return false;
                dims.emplace_back(st < 0 ? -st : st, sz);
            }
            std::sort(dims.begin(), dims.end());
            int64_t max_offset = 0;
            bool nested_ok = true;
            for (const auto& [abs_st, sz] : dims) {
                if (abs_st <= max_offset) {
                    nested_ok = false;
                    break;
                }
                const int64_t span = sz - 1;
                if (abs_st > (std::numeric_limits<int64_t>::max() - max_offset) / span) {
                    nested_ok = false;
                    break;
                }
                max_offset += span * abs_st;
            }
            if (nested_ok) return true;

            // Exact O(H) check for interleaved [slots, H, 128, 64] block layouts where
            // inner [128, 64] elements are non-overlapping and every distinct (slot, head)
            // block interval [base, base + inner_span] is disjoint.
            const int64_t slots = t.size(0);
            const int64_t heads = t.size(1);
            const __int128 s0 = t.stride(0);
            const __int128 s1 = t.stride(1);
            const __int128 s2 = t.stride(2);
            const __int128 s3 = t.stride(3);
            const __int128 abs2 = s2 < 0 ? -s2 : s2;
            const __int128 abs3 = s3 < 0 ? -s3 : s3;
            const bool inner_ok =
                (abs3 > 0 && abs2 > __int128(63) * abs3) ||
                (abs2 > 0 && abs3 > __int128(127) * abs2);
            if (!inner_ok) return false;
            const __int128 inner_span = __int128(127) * abs2 + __int128(63) * abs3;
            auto abs128 = [](__int128 x) { return x < 0 ? -x : x; };
            if (slots > 1 && abs128(s0) <= inner_span) return false;
            if (heads > 1 && abs128(s1) <= inner_span) return false;
            if (slots > 1 && heads > 1) {
                const __int128 max_ds = slots - 1;
                for (int64_t dh = 1; dh < heads; ++dh) {
                    const __int128 target = -__int128(dh) * s1;
                    const __int128 q = target / s0;
                    for (__int128 cand = q - 1; cand <= q + 1; ++cand) {
                        __int128 ds = cand;
                        if (ds < -max_ds) ds = -max_ds;
                        if (ds > max_ds) ds = max_ds;
                        if (abs128(ds * s0 + __int128(dh) * s1) <= inner_span) return false;
                    }
                }
            }
            return true;
        };
        TORCH_CHECK(is_non_overlapping(final_s),
                    "final_state / state_pool must not have internally overlapping elements");
    }

    // Validate aliases on original caller views before any staging clones/gathers.
    flashkda::layout::check_aliases(
        {&qk_raw, &v_raw, &conv_weight, &g, &beta, &A_log, &dt_bias},
        out, initial, final_s);
    for (const auto* x : {&qk_raw, &v_raw, &conv_weight, &has_init_t, &g, &beta,
                          &A_log, &dt_bias, &out, &initial, &final_s}) {
        TORCH_CHECK(!flashkda::layout::same_storage(conv_pool, *x),
                    "conv_pool must not share storage with any other input, output, or state");
    }
    if (has_init_t.defined()) {
        TORCH_CHECK(!flashkda::layout::same_storage(has_init_t, out) &&
                        !flashkda::layout::same_storage(has_init_t, final_s),
                    "has_initial_state must not share storage with writable output or state");
    }

    // Record all original caller allocations on the launch stream before staging replaces views.
    const auto cuda_stream = c10::cuda::getCurrentCUDAStream(g.get_device());
    const auto stream = pla::current_stream(g.get_device());
    flashkda::layout::record_tensors(
        {&qk_raw, &v_raw, &conv_weight, &conv_pool, &has_init_t, &g, &beta, &A_log, &dt_bias},
        cuda_stream);
    flashkda::layout::record_tensors(
        {&out, &initial, &final_s, &cu_t, &indices},
        cuda_stream);

    // Query capture state once for safe eager-only checks/narrowing.
    hggcStreamCaptureStatus cap_status = hggcStreamCaptureStatusNone;
    const bool capturing = (hggcStreamIsCapturing(stream, &cap_status) == hggcSuccess) &&
                           (cap_status != hggcStreamCaptureStatusNone);

    // Normalize metadata tensors, checking int64 range before narrowing and protecting against aliases.
    auto preserve_metadata = [&](torch::Tensor& meta) {
        if (!meta.defined()) return;
        const bool alias = flashkda::layout::same_storage(meta, out) ||
                           flashkda::layout::same_storage(meta, final_s) ||
                           flashkda::layout::same_storage(meta, conv_pool);
        if (alias || !meta.is_contiguous())
            meta = meta.clone(at::MemoryFormat::Contiguous);
    };
    if (is_varlen) preserve_metadata(cu_t);
    if (has_init_t.defined()) preserve_metadata(has_init_t);
    if (indexed_state) preserve_metadata(indices);

    // Sanity-only metadata validation before int64 narrowing, pool gather, or compute kernels.
    // Skips device value reads automatically during Graph capture via sanity.values_enabled().
    const pla::sanity::Context sanity("flashkda_conv_fwd", g);
    if (sanity) {
        std::vector<int64_t> cu_vals;
        if (is_varlen) {
            cu_vals = sp::offsets(sanity, cu_t, T64, "cu_seqlens", /*allow_i64=*/true);
        } else {
            cu_vals = {0, T64};
        }
        if (raw_cu_seqlens_opt.has_value()) {
            sanity.check(raw_cu_seqlens_opt->size() == size_t(N64 + 1),
                         "raw_cu_seqlens must have N+1 entries");
            sp::offset_values(sanity, *raw_cu_seqlens_opt, T64, "raw_cu_seqlens");
            if (sanity.values_enabled())
                sanity.check(cu_vals == *raw_cu_seqlens_opt,
                             "raw_cu_seqlens must equal device cu_seqlens");
        }
        if (sanity.values_enabled() && indexed_state) {
            const auto slot_vals = sanity.integers(indices);
            std::set<int64_t> seen_conv, seen_state;
            const int64_t conv_cap = conv_pool.size(0);
            const int64_t state_cap = final_s.defined() ? final_s.size(0) : 0;
            for (int64_t i = 0; i < N64; ++i) {
                const int64_t s = slot_vals[i];
                const bool nonempty = !is_varlen || cu_vals[i] < cu_vals[i + 1];
                if (nonempty && s >= 0 && s < conv_cap)
                    sanity.check(seen_conv.insert(s).second,
                                 "state_indices duplicate writable conv_pool slot at sequence ", i);
                if (final_s.defined() && s >= 0 && s < state_cap)
                    sanity.check(seen_state.insert(s).second,
                                 "state_indices duplicate writable final_state slot at sequence ", i);
            }
        }
    }

    if (is_varlen && cu_t.scalar_type() == torch::kLong) {
        TORCH_CHECK(!capturing,
                    "flashkda_conv_fwd Graph capture requires int32 cu_seqlens");
        if (raw_cu_seqlens_opt.has_value() &&
            raw_cu_seqlens_opt->size() == size_t(N64 + 1)) {
            for (int64_t v : *raw_cu_seqlens_opt) {
                TORCH_CHECK(v >= std::numeric_limits<int32_t>::min() &&
                            v <= std::numeric_limits<int32_t>::max(),
                            "cu_seqlens value ", v, " exceeds int32 range");
            }
        } else {
            const auto host = cu_t.to(torch::kCPU).contiguous();
            const int64_t* p = host.data_ptr<int64_t>();
            for (int64_t i = 0; i < host.numel(); ++i) {
                TORCH_CHECK(p[i] >= std::numeric_limits<int32_t>::min() &&
                            p[i] <= std::numeric_limits<int32_t>::max(),
                            "cu_seqlens value ", p[i], " exceeds int32 range");
            }
        }
        cu_t = cu_t.to(torch::kInt32);
    }

    const pla::instrument::PrefillRange profile_range(
        N, T, 64, 128, H, H, get_dtype_string(g), true,
        is_varlen ? &cu_t : nullptr, static_cast<float>(lower_bound));

    // Stage misaligned/strided inputs into 16B-aligned contiguous buffers (no-op on aligned views).
    auto needs_raw_stage = [](const torch::Tensor& x) {
        const int64_t s = x.size(0) > 1 ? x.stride(0) : x.size(1);
        return s < x.size(1) || (s % 8) != 0 ||
               (reinterpret_cast<uintptr_t>(x.data_ptr()) & 15) != 0;
    };
    if (needs_raw_stage(qk_raw)) qk_raw = qk_raw.clone(at::MemoryFormat::Contiguous);
    if (needs_raw_stage(v_raw)) v_raw = v_raw.clone(at::MemoryFormat::Contiguous);
    flashkda::layout::stage_dense(conv_weight, 16);
    flashkda::layout::stage_dense(g, 16);
    if (!flashkda::layout::beta_native(beta))
        beta = beta.clone(at::MemoryFormat::Contiguous);
    if (A_log.scalar_type() != torch::kFloat32) A_log = A_log.to(torch::kFloat32);
    flashkda::layout::stage_dense(A_log, 4);
    A_log = A_log.reshape({H});
    if (dt_bias.scalar_type() != torch::kFloat32) dt_bias = dt_bias.to(torch::kFloat32);
    flashkda::layout::stage_dense(dt_bias, 16);
    dt_bias = dt_bias.reshape({H, 64});

    const int32_t* cu = is_varlen ? cu_t.data_ptr<int32_t>() : nullptr;
    const bool* has_init_ptr = has_init_t.defined() ? has_init_t.data_ptr<bool>() : nullptr;

    // Stage misaligned/odd-stride conv_pool views into a compact [N, 3, H*256] scratch buffer
    // via a device-side masked gather/scatter so invalid indices and empty sequences never
    // read or overwrite unowned slots in either eager or Graph capture/replay modes.
    torch::Tensor conv_indices_t = indices;
    torch::Tensor conv_pool_target;
    torch::Tensor conv_publish_indices;
    const bool pool_aligned =
        (reinterpret_cast<uintptr_t>(conv_pool.data_ptr()) & 3) == 0 &&
        (conv_pool.size(0) <= 1 || (conv_pool.stride(0) & 1) == 0) &&
        (conv_pool.stride(1) & 1) == 0;
    if (!pool_aligned) {
        conv_pool_target = conv_pool;
        conv_publish_indices = conv_indices_t;
        conv_pool = torch::empty({N, 3, H * 256}, conv_pool_target.options());
        const int gerr = flashkda::launch_dim64_gather_conv_pool_slots(
            conv_pool_target.data_ptr(), conv_pool.data_ptr(),
            conv_publish_indices.defined() ? conv_publish_indices.data_ptr<int32_t>() : nullptr,
            cu, has_init_ptr,
            N, int(conv_pool_target.size(0)), H * 256,
            conv_pool_target.size(0) > 1 ? conv_pool_target.stride(0) : 0,
            conv_pool_target.stride(1),
            stream);
        TORCH_CHECK(gerr == int(hggcSuccess),
                    "FlashKDA DK=64 conv_pool gather failed: ", gerr);
        conv_indices_t = torch::Tensor();
    }

    // Stage misaligned BF16 output views for scan_fast's uint4 stores.
    torch::Tensor output_target;
    if (!flashkda::layout::dense(out, 16)) {
        output_target = out;
        out = out.clone(at::MemoryFormat::Contiguous);
    }

    // Stage misaligned/strided recurrent states via device-side masked gather/scatter
    // (zero host sync, Graph-safe, skips invalid slots without touching slot 0).
    torch::Tensor state_target;
    torch::Tensor state_scratch;
    torch::Tensor state_publish_indices;
    const bool initial_dense = !initial.defined() || flashkda::layout::dense(initial, 16);
    const bool final_dense = !final_s.defined() || flashkda::layout::dense(final_s, 16);
    if (!initial_dense || !final_dense) {
        state_publish_indices = indices;
        const int32_t* st_idx_ptr =
            state_publish_indices.defined() ? state_publish_indices.data_ptr<int32_t>() : nullptr;
        if (initial.defined()) {
            torch::Tensor init_scratch = torch::empty({N, H, 128, 64}, initial.options());
            const int gerr = flashkda::launch_dim64_gather_state_slots(
                initial.data_ptr<float>(), init_scratch.data_ptr<float>(), st_idx_ptr,
                N, int(initial.size(0)), H,
                initial.size(0) > 1 ? initial.stride(0) : 0,
                initial.stride(1), initial.stride(2), initial.stride(3),
                stream);
            TORCH_CHECK(gerr == int(hggcSuccess),
                        "FlashKDA DK=64 initial_state gather failed: ", gerr);
            initial = std::move(init_scratch);
        }
        if (final_s.defined()) {
            state_target = final_s;
            state_scratch = torch::empty({N, H, 128, 64}, final_s.options());
            final_s = state_scratch;
        }
        indices = torch::Tensor();
    }

    flashkda::ConditionedArguments cond{};
    cond.q = nullptr;
    cond.k = nullptr;
    cond.v = nullptr;
    cond.g = g.data_ptr();
    cond.beta = beta.data_ptr();
    cond.a_log = A_log.data_ptr<float>();
    cond.dt_bias = dt_bias.data_ptr<float>();
    cond.out = out.data_ptr();
    cond.initial_state = initial.defined() ? initial.data_ptr() : nullptr;
    cond.final_state = final_s.defined() ? final_s.data_ptr() : nullptr;
    cond.cu = cu;
    cond.indices = indices.defined() ? indices.data_ptr<int32_t>() : nullptr;
    cond.tokens = T;
    cond.heads = H;
    cond.sequences = N;
    cond.beta_stride = int(beta.stride(0));
    cond.q_stride = int64_t(H) * 64;
    cond.k_stride = int64_t(H) * 64;
    cond.v_stride = int64_t(H) * 128;
    cond.initial_slots = initial.defined() ? int(initial.size(0)) : 0;
    cond.final_slots = final_s.defined() ? int(final_s.size(0)) : 0;
    cond.state_fp32 = true;
    cond.fla_normalization = false;
    cond.scale = scale;
    cond.lower_bound = lower_bound;

    flashkda::Dim64ConvArguments conv_args{};
    conv_args.qk_raw = qk_raw.data_ptr();
    conv_args.v_raw = v_raw.data_ptr();
    conv_args.conv_weight = conv_weight.data_ptr<float>();
    conv_args.conv_pool = conv_pool.data_ptr();
    conv_args.has_initial_state = has_init_ptr;
    conv_args.conv_indices = conv_indices_t.defined() ? conv_indices_t.data_ptr<int32_t>() : nullptr;
    conv_args.v_conv = nullptr;
    conv_args.stride_qk_tok = qk_raw.size(0) > 1 ? qk_raw.stride(0) : qk_raw.size(1);
    conv_args.stride_v_tok = v_raw.size(0) > 1 ? v_raw.stride(0) : v_raw.size(1);
    conv_args.stride_pool_slot = conv_pool.size(0) > 1 ? conv_pool.stride(0) : conv_pool.size(1) * conv_pool.size(2);
    conv_args.stride_pool_row = conv_pool.stride(1);
    conv_args.pool_slots = int(conv_pool.size(0));

    const int tiles = flashkda::dim64_tile_count(T, N);
    auto workspace = torch::empty(
        {int64_t(flashkda::dim64_conv_workspace_bytes(T, H, N))},
        g.options().dtype(torch::kByte));

    if (is_varlen) {
        int valid_tokens = -1;
        bool launch_padding = true;
        // During Graph capture, always capture the padding kernel with valid_tokens=-1
        // so replays read the live device cu_seqlens[N] endpoint if sequence lengths shrink.
        if (!capturing && raw_cu_seqlens_opt.has_value()) {
            const auto& raw_cu = raw_cu_seqlens_opt.value();
            if (raw_cu.size() == size_t(N + 1)) {
                const int64_t endpoint = raw_cu.back();
                launch_padding = endpoint >= 0 && endpoint < T;
                if (launch_padding) valid_tokens = int(endpoint);
            }
        }
        if (launch_padding) {
            launch_flashkda_zero_padded_output_tail(
                reinterpret_cast<void*>(out.data_ptr<at::BFloat16>()),
                T, H, N, cu, valid_tokens, stream);
        }
    }

    const int err = flashkda::launch_dim64_conv(
        cond, conv_args, stream, workspace.data_ptr(), tiles);
    TORCH_CHECK(err == int(hggcSuccess), "FlashKDA DK=64 fused conv launch failed: ", err);

    if (state_target.defined()) {
        const int serr = flashkda::launch_dim64_scatter_state_slots(
            state_scratch.data_ptr<float>(), state_target.data_ptr<float>(),
            state_publish_indices.defined() ? state_publish_indices.data_ptr<int32_t>() : nullptr,
            N, int(state_target.size(0)), H,
            state_target.size(0) > 1 ? state_target.stride(0) : 0,
            state_target.stride(1), state_target.stride(2), state_target.stride(3),
            stream);
        TORCH_CHECK(serr == int(hggcSuccess),
                    "FlashKDA DK=64 final_state scatter failed: ", serr);
    }
    if (conv_pool_target.defined()) {
        const int serr = flashkda::launch_dim64_scatter_conv_pool_slots(
            conv_pool.data_ptr(), conv_pool_target.data_ptr(),
            conv_publish_indices.defined() ? conv_publish_indices.data_ptr<int32_t>() : nullptr,
            cu, N, int(conv_pool_target.size(0)), H * 256,
            conv_pool_target.size(0) > 1 ? conv_pool_target.stride(0) : 0,
            conv_pool_target.stride(1),
            stream);
        TORCH_CHECK(serr == int(hggcSuccess),
                    "FlashKDA DK=64 conv_pool scatter failed: ", serr);
    }
    if (output_target.defined()) output_target.copy_(out);
}

// flashkda_cp_stages: debug view of the CP pipeline's first two passes.  Runs
// K1 + pre_scan + merge and stops, returning {chain_state, carries}.  The carry
// of segment i must equal the serial final_state of the prefix ending at that
// segment's first token, which is what makes the merge independently testable
// instead of only observable through the final output.
std::vector<torch::Tensor> flashkda_cp_stages(
    torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor g,
    torch::Tensor beta, torch::Tensor A_log, torch::Tensor dt_bias,
    double scale, double lower_bound,
    c10::optional<torch::Tensor> initial_state_opt,
    c10::optional<torch::Tensor> cu_seqlens_opt,
    c10::optional<std::vector<int64_t>> raw_cu_seqlens_opt) {
    if (pla::bypass::enabled()) {
        if (pla::instrument::show_params()) pla::instrument::dump_metadata("flashkda_cp_stages",
            {{"q", &q}, {"k", &k}, {"v", &v}, {"g", &g}, {"beta", &beta},
             {"A_log", &A_log}, {"dt_bias", &dt_bias},
             {"initial_state", initial_state_opt.has_value() ? &initial_state_opt.value() : nullptr},
             {"cu_seqlens", cu_seqlens_opt.has_value() ? &cu_seqlens_opt.value() : nullptr}});
        const c10::cuda::OptionalCUDAGuard guard(q.is_cuda()
            ? c10::optional<c10::Device>(q.device()) : c10::nullopt);
        auto options = q.options().dtype(torch::kBFloat16);
        return {pla::bypass::output({2, 0, q.size(1), 128, 128}, options),
                pla::bypass::output({0, q.size(1), 128, 128}, options)};
    }
    const pla::sanity::Context sanity("flashkda_cp_stages", q);
    TORCH_CHECK(q.is_cuda() && q.dtype() == torch::kBFloat16 && q.dim() == 3,
                "q bf16 CUDA [T,H,D]");
    const c10::cuda::CUDAGuard device_guard(q.device());
    if (sanity) {
        sanity_prepare_inputs(sanity, q, k, g, beta, A_log, dt_bias,
                              scale, lower_bound, cu_seqlens_opt, raw_cu_seqlens_opt);
        sanity_v(sanity, q, v);
        if (initial_state_opt.has_value()) {
            const auto& state = initial_state_opt.value();
            sanity.tensor(state, "initial_state");
            const int64_t N = cu_seqlens_opt.has_value() ? cu_seqlens_opt->numel() - 1 : 1;
            sanity.check(state.dim() == 4 && state.size(0) == N && state.size(1) == q.size(1) &&
                             state.size(2) == 128 && state.size(3) == 128 &&
                             (state.scalar_type() == torch::kFloat32 ||
                              state.scalar_type() == torch::kBFloat16),
                         "initial_state must be bf16/fp32 [N,H,128,128]");
        }
    }
    const int T_total = q.size(0), H = q.size(1);
    TORCH_CHECK(q.size(2) == 128, "D must be 128");

    const bool is_varlen = cu_seqlens_opt.has_value();
    int N = 1; const int32_t* cu = nullptr; torch::Tensor cu_t; int total_tiles;
    if (is_varlen) {
        cu_t = cu_seqlens_opt.value();
        TORCH_CHECK(cu_t.dtype() == torch::kInt32 || cu_t.dtype() == torch::kLong,
                    "cu_seqlens must be int32 or int64");
        if (cu_t.dtype() == torch::kLong) cu_t = cu_t.to(torch::kInt32);
        N = cu_t.numel() - 1; cu = cu_t.data_ptr<int32_t>();
        total_tiles = (T_total + KDA_CHUNK - 1) / KDA_CHUNK + N;
    } else {
        total_tiles = (T_total + KDA_CHUNK - 1) / KDA_CHUNK;
    }

    torch::Tensor init_state;
    const void* init_ptr = nullptr;
    if (initial_state_opt.has_value()) {
        init_state = initial_state_opt.value().to(torch::kBFloat16).contiguous();
        init_ptr = reinterpret_cast<const void*>(init_state.data_ptr<at::BFloat16>());
    }

    const auto torch_stream = c10::cuda::getCurrentCUDAStream(q.get_device());
    const Tc02Schedule schedule;
    auto cp_cached = get_or_build_cp_plan(
        T_total, H, N, is_varlen, cu_t, raw_cu_seqlens_opt,
        q, torch_stream, schedule, lower_bound);
    const CpPlan& cp = cp_cached->plan;
    TORCH_CHECK(cp.engage,
                "flashkda_cp_stages: CP did not engage for T=", T_total,
                " H=", H, " N=", N, "; set PLA_FLASHKDA_CP=2 and a segment "
                "floor small enough to split this shape");

    const torch::Tensor& seg_tbl_d = cp_cached->seg_tbl_d;
    const torch::Tensor& seq_seg_d = cp_cached->seq_seg_d;

    TORCH_CHECK(beta.is_cuda() && beta.device() == q.device()
                    && beta.dtype() == torch::kBFloat16 && beta.dim() == 2
                    && beta.size(0) == T_total && beta.size(1) == H
                    && beta.stride(1) == 1 && beta.stride(0) >= H
                    && beta.stride(0) <= std::numeric_limits<int>::max(),
                "beta must be bf16 CUDA [T_total,H] contiguous in H");
    auto opt_bf16 = torch::TensorOptions().dtype(torch::kBFloat16).device(q.device());
    const int64_t nht = int64_t(H) * total_tiles;
    auto ws_storage = torch::empty(
        {nht * flashkda::WS_SLOT_UNITS + tile_prefix_units(N, is_varlen)},
        opt_bf16);
    auto ws = ws_storage.narrow(0, 0, nht * flashkda::WS_SLOT_UNITS)
                  .view({nht, flashkda::WS_SLOT_UNITS});
    // Zeroed so an unwritten slot reads as zero instead of stale allocator bytes.
    const bool fp16_state =
        !flashkda::host_runtime::current_device_is_tc01()
        && cp_env_int("PLA_FLASHKDA_CP_STATE_FP16", 0) != 0;
    auto opt_cp_state = fp16_state
        ? opt_bf16.dtype(torch::kFloat16) : opt_bf16;
    auto chain_state = torch::zeros({2, cp.n_seg, H, 128, 128}, opt_cp_state);
    auto carries = torch::zeros({cp.n_seg, H, 128, 128}, opt_cp_state);

    const float gate_scale = float(lower_bound * 1.4426950408889634);
    const hggcStream_t stream = pla::current_stream(q.get_device());

    launch_flashkda_prepare(
        reinterpret_cast<const void*>(q.data_ptr<at::BFloat16>()),
        reinterpret_cast<const void*>(k.data_ptr<at::BFloat16>()),
        reinterpret_cast<const void*>(g.data_ptr<at::BFloat16>()),
        reinterpret_cast<const void*>(beta.data_ptr<at::BFloat16>()),
        A_log.data_ptr<float>(), dt_bias.data_ptr<float>(),
        float(scale), gate_scale, T_total, H, int(beta.stride(0)),
        flashkda::layout::token_stride(q), flashkda::layout::token_stride(k),
        N, total_tiles, cu, is_varlen,
        0, total_tiles, 0, H, nullptr,
        reinterpret_cast<void*>(ws.data_ptr<at::BFloat16>()),
        /*force_plain=*/true, /*cp_fma_front=*/cp.fma_front,
        /*fp16_kd_qd=*/fp16_state,
        flashkda::KrWorkspaceLayout::kNormalRaw, stream);

    launch_flashkda_cp_prescan(
        reinterpret_cast<const void*>(v.data_ptr<at::BFloat16>()),
        flashkda::layout::token_stride(v),
        reinterpret_cast<const void*>(beta.data_ptr<at::BFloat16>()),
        reinterpret_cast<const void*>(ws.data_ptr<at::BFloat16>()),
        chain_state.data_ptr(), fp16_state,
        T_total, H, cp.n_seg, total_tiles,
        seg_tbl_d.data_ptr<int32_t>(), cp.bv, stream, cp.automatic_nt256);

    (cp.automatic_short_merge ? launch_flashkda_cp_merge_short_auto
                                  : launch_flashkda_cp_merge)(
        chain_state.data_ptr(), init_ptr, carries.data_ptr(), fp16_state,
        /*init_state_indices=*/nullptr, /*init_state_is_fp32=*/false,
        seq_seg_d.data_ptr<int32_t>(), H, N, cp.n_seg, stream);

    hggcError_t e = hggcPeekAtLastError();
    TORCH_CHECK(e == hggcSuccess, "flashkda_cp_stages launch failed: ",
                hggcGetErrorString(e));
    return {chain_state, carries};
}

// flashkda_cp_plan: host-only probe of the CP dispatch decision.  Same inputs
// and same env overrides as flashkda_fwd, no kernels launched — the accuracy
// tests use it to assert CP really engaged, and the crossover sweep uses it to
// report the segmentation it measured.
py::dict flashkda_cp_plan(int64_t T_total, int64_t H,
                          c10::optional<torch::Tensor> cu_seqlens_opt,
                          c10::optional<std::vector<int64_t>>
                              raw_cu_seqlens_opt,
                          bool use_measured_schedule) {
    if (pla::sanity::enabled()) {
        TORCH_CHECK(T_total > 0 && T_total <= std::numeric_limits<int>::max() &&
                        H > 0 && H <= std::numeric_limits<int>::max(),
                    "PLA_SANITY_CHECK [flashkda_cp_plan]: T_total/H must be positive int32 values");
        if (cu_seqlens_opt.has_value()) {
            const auto& cu = cu_seqlens_opt.value();
            TORCH_CHECK(cu.dim() == 1 && cu.is_contiguous() && cu.numel() >= 2 &&
                            cu.numel() < std::numeric_limits<int>::max() &&
                            (cu.is_cuda() || cu.device().is_cpu()) &&
                            (cu.scalar_type() == torch::kInt32 || cu.scalar_type() == torch::kInt64),
                        "PLA_SANITY_CHECK [flashkda_cp_plan]: cu_seqlens must be contiguous int32/int64 [N+1]");
            if (cu.is_cuda()) {
                const pla::sanity::Context sanity("flashkda_cp_plan", cu);
                const auto values = sp::offsets(sanity, cu, T_total, "cu_seqlens", true);
                if (raw_cu_seqlens_opt.has_value() && sanity.values_enabled())
                    sanity.check(values == raw_cu_seqlens_opt.value(),
                                 "raw_cu_seqlens must equal device cu_seqlens");
            } else if (raw_cu_seqlens_opt.has_value()) {
                const auto host = cu.to(torch::kInt64);
                const auto* data = host.data_ptr<int64_t>();
                const std::vector<int64_t> values(data, data + host.numel());
                TORCH_CHECK(values == raw_cu_seqlens_opt.value(),
                            "PLA_SANITY_CHECK [flashkda_cp_plan]: raw_cu_seqlens must equal CPU cu_seqlens");
            }
        }
    }
    const bool is_varlen = cu_seqlens_opt.has_value();
    c10::cuda::OptionalCUDAGuard device_guard;
    torch::Tensor cu_t;
    int N = 1;
    if (is_varlen) {
        cu_t = cu_seqlens_opt.value();
        if (cu_t.is_cuda()) device_guard.set_device(cu_t.device());
        N = int(cu_t.numel()) - 1;
    }
    const auto raw_cu = resolve_raw_cu(
        int(T_total), N, is_varlen, cu_t, raw_cu_seqlens_opt);
    if (pla::sanity::enabled()) {
        TORCH_CHECK(raw_cu.size() == size_t(N + 1) && raw_cu.front() == 0,
                    "PLA_SANITY_CHECK [flashkda_cp_plan]: invalid raw_cu_seqlens shape/start");
        for (size_t i = 1; i < raw_cu.size(); ++i)
            TORCH_CHECK(raw_cu[i] >= raw_cu[i - 1] && raw_cu[i] <= T_total,
                        "PLA_SANITY_CHECK [flashkda_cp_plan]: offsets must be monotonic within T_total");
        TORCH_CHECK(N <= std::numeric_limits<int>::max() / H,
                    "PLA_SANITY_CHECK [flashkda_cp_plan]: N*H exceeds kernel int32 ABI");
    }
    const Tc02Schedule schedule;
    CpConfig config = schedule.requested;
    if (use_measured_schedule)
        config = tc02_measured_cp_config(
            config, int(T_total), int(H), N, is_varlen,
            flashkda::host_runtime::current_architecture(), raw_cu_seqlens_opt, -5.0, schedule);
    CpPlan cp = plan_cp_dispatch(
        int(T_total), int(H), N, is_varlen, config,
        [&](std::vector<int64_t>& seq_len, std::vector<int64_t>& tok_begin) {
            for (int i = 0; i < N; ++i) {
                tok_begin[i] = raw_cu[size_t(i)];
                seq_len[i] = raw_cu[size_t(i + 1)] - raw_cu[size_t(i)];
            }
        });
    py::dict d;
    d["engage"] = cp.engage;
    d["fma_front"] = cp.fma_front;
    d["n_seg"] = cp.n_seg;
    d["bv"] = cp.bv;
    d["cu_count"] = cp_cu_count();
    // Longest segment in CH tiles: the CP critical path, and the quantity the
    // AUTO gate is really trying to minimise.
    int max_seg_tiles = 0;
    for (int s = 0; s < cp.n_seg; ++s) {
        const int len =
            cp.seg_tbl[size_t(s) * flashkda::KDA_SEG_STRIDE +
                       flashkda::KDA_SEG_LEN];
        max_seg_tiles = std::max(max_seg_tiles,
                                 (len + KDA_CHUNK - 1) / KDA_CHUNK);
    }
    d["max_seg_tiles"] = max_seg_tiles;
    // The exact tables the kernels are handed, so a test can verify the
    // segmentation rather than infer it.  bt64_align/seg_bt expose the
    // BT64-quantized schedule of the composed BT64xCP pipeline.
    d["seg_tbl"] = cp.seg_tbl;
    d["seq_seg"] = cp.seq_seg;
    d["bt64_align"] = cp.bt64_align;
    d["seg_bt"] = cp.seg_bt;
    return d;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("_cp_graph_owner_stats", &cp_graph_owner_stats);
    m.def("_cp_graph_owner_wait", [](uint64_t count, unsigned timeout_ms) {
        py::gil_scoped_release release;
        return pla_graph_owner_experiment::owner().wait_for_releases(count, timeout_ms);
    });
    m.def("_cp_graph_owner_shutdown", [] {
        py::gil_scoped_release release;
        // Python atexit runs this while Torch/PPU are still alive. Live Graph
        // references survive cache clear; late callbacks are quarantined by Owner.
        clear_cp_plan_cache();
        pla_graph_owner_experiment::owner().shutdown_before_runtime_teardown();
    });

    (void)pla::bypass::enabled();
    (void)pla::instrument::show_params();
    (void)pla::instrument::perf_instrument();

    m.def("flashkda_prepare", &flashkda_prepare,
          "FlashKDA Kernel1 prepare (returns 6 workspace tensors)",
          py::arg("q"), py::arg("k"), py::arg("g"), py::arg("beta"),
          py::arg("A_log"), py::arg("dt_bias"), py::arg("scale"),
          py::arg("lower_bound"),
          py::arg("cu_seqlens") = c10::optional<torch::Tensor>());
    m.def("flashkda_fwd", &flashkda_fwd,
          "FlashKDA full forward (prepare + recurrence); writes out and, "
          "when supplied, final_state",
          py::arg("q"), py::arg("k"), py::arg("v"), py::arg("g"), py::arg("beta"),
          py::arg("A_log"), py::arg("dt_bias"), py::arg("out"), py::arg("scale"),
          py::arg("lower_bound"),
          py::arg("initial_state") = c10::optional<torch::Tensor>(),
          py::arg("final_state") = c10::optional<torch::Tensor>(),
          py::arg("cu_seqlens") = c10::optional<torch::Tensor>(),
          py::arg("state_indices") = c10::optional<torch::Tensor>(),
          py::arg("raw_cu_seqlens") =
              c10::optional<std::vector<int64_t>>(),
          py::arg("track_state") = c10::optional<torch::Tensor>(),
          py::arg("track_chunk_idx") = c10::optional<torch::Tensor>());
    m.def("flashkda_conv_fwd", &flashkda_conv_fwd,
          "FlashKDA TC02 DK=64 fused split-(qk, v) causal_conv1d + prepare + scan",
          py::arg("qk_raw"), py::arg("v_raw"),
          py::arg("conv_weight"), py::arg("conv_pool"),
          py::arg("has_initial_state") = c10::optional<torch::Tensor>(),
          py::arg("g"), py::arg("beta"),
          py::arg("A_log"), py::arg("dt_bias"),
          py::arg("out"), py::arg("scale"), py::arg("lower_bound"),
          py::arg("initial_state") = c10::optional<torch::Tensor>(),
          py::arg("final_state") = c10::optional<torch::Tensor>(),
          py::arg("cu_seqlens") = c10::optional<torch::Tensor>(),
          py::arg("state_indices") = c10::optional<torch::Tensor>(),
          py::arg("raw_cu_seqlens") =
              c10::optional<std::vector<int64_t>>());
    m.def("flashkda_cp_plan", &flashkda_cp_plan,
          "Probe CP dispatch. The measured schedule assumes the qualified indexed FP32 input contract.",
          py::arg("T_total"), py::arg("H"),
          py::arg("cu_seqlens") = c10::optional<torch::Tensor>(),
          py::arg("raw_cu_seqlens") =
              c10::optional<std::vector<int64_t>>(),
          py::arg("use_measured_schedule") = false);
    m.def("flashkda_cp_stages", &flashkda_cp_stages,
          "CP debug: K1 + pre_scan + merge only -> (chain_state, carries)",
          py::arg("q"), py::arg("k"), py::arg("v"), py::arg("g"), py::arg("beta"),
          py::arg("A_log"), py::arg("dt_bias"), py::arg("scale"),
          py::arg("lower_bound"),
          py::arg("initial_state") = c10::optional<torch::Tensor>(),
          py::arg("cu_seqlens") = c10::optional<torch::Tensor>(),
          py::arg("raw_cu_seqlens") =
              c10::optional<std::vector<int64_t>>());
    m.def("flashkda_cp_plan_cache_clear", &clear_cp_plan_cache,
          "Clear the bounded FlashKDA CP plan cache and reset its counters");
    m.def("flashkda_cp_plan_cache_stats", &cp_plan_cache_stats,
          "Return FlashKDA CP plan cache hit/transfer counters");
}
