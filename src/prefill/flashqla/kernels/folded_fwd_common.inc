// Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

// Included in the width-specific namespace after fused_fwd_cute.cu.
// The folded path computes R = K^T A times the reverse gates and M = Pg Ag.
// The recurrent CTA only has to form residuals and apply these coefficients.
constexpr int FoldedAElements = FF_CS * (FF_DK + FF_CS);
constexpr int FoldedTsmPad = 1024;

// Private folded forward: dead intermediates are absent and V holds Groups halves.
// 1 KiB stagger places K/V/Q/A in distinct 4-group TSM slices (Groups 0/1/2/3)
// while keeping TOTAL <= 65536 B (4 blocks/CU).
template <int Groups = 1>
struct FoldedForwardSmemLayout {
  static constexpr int K = 0;
  static constexpr int V = K + FF_NBUF * FF_KELEMS * 2 + FoldedTsmPad;
  static constexpr int Q = V + FF_NBUF * FF_CS * 64 * Groups * 2 + FoldedTsmPad;
  static constexpr int A = Q + FF_NBUF * FF_KELEMS * 2 + FoldedTsmPad;
  static constexpr int G = A + FF_NBUF * FoldedAElements * 2;
  static constexpr int TOTAL = G + FF_NBUF * FF_CS * 4;
  static constexpr int KT=0,AGSWZ=0,HSTMT=0,WSWZ=0,VDSWZ=0,GVDSWZ=0;
  static constexpr int PG=0,B=0,GEXP=0,GREV=0,GLOG=0;
};

// State preparation consumes K, V, R and decay only. In particular it never
// publishes Q or the output coefficient M, and needs no shared accumulators.
// 1 KiB stagger places K/V/A in TSM Groups 0/1/2 while keeping TOTAL <= 43520 B (6 blocks/CU).
template <int Groups>
struct FoldedStateSmemLayout {
  static constexpr int K = 0;
  static constexpr int V = K + FF_NBUF * FF_KELEMS * 2 + FoldedTsmPad;
  static constexpr int A = V + FF_NBUF * FF_CS * 64 * Groups * 2 + FoldedTsmPad;
  static constexpr int G = A + FF_NBUF * FF_CS * FF_DK * 2;
  static constexpr int TOTAL = G + FF_NBUF * FF_CS * 4;
  static constexpr int Q = 0, KT = 0, AGSWZ = 0, HSTMT = 0, WSWZ = 0;
  static constexpr int VDSWZ = 0, GVDSWZ = 0, PG = 0, B = 0;
  static constexpr int GEXP = 0, GREV = 0, GLOG = 0;
};

#if defined(FLASHQLA_ARCH_150)
using FoldE = __ppu_bfloat16;

// A channel-major R chunk is packed [DK,actual], including partial chunks.
template <typename Element>
__device__ __forceinline__ void ff_aiu_load_channel_major_r(
    Element* dst,const Element* src,int actual) {
#if defined(FLASHQLA_ARCH_150)
  using Load=flashqla::PpuAiuLoad<32*32*16,
      typename fq::ElementTraits<Element>::CuteType,false,32,32,true>;
  cute::AiuDesc desc;
  desc.init(reinterpret_cast<const uint8_t*>(src),FF_DK,actual,actual);
  CUTE_UNROLL
  for(int cube=0;cube<FF_DK/32;++cube) {
    uint32_t address=static_cast<uint32_t>(__cvta_generic_to_shared(dst+cube*1024));
    Load::copy(reinterpret_cast<void*>(static_cast<uintptr_t>(address)),
        reinterpret_cast<const void*>(src),desc,0,cube*32);
  }
#endif
}

// Swizzled AIU write for V [rows, Width] -> (Width/32) contiguous 32x32 cubes.
template <typename Element, int Width>
__device__ __forceinline__ void ff_aiu_swzl_write_v_cs32(
    Element* smem, const Element* gmem, int64_t row_stride_elems, int rows) {
#if defined(FLASHQLA_ARCH_150)
  using AiuWriteCube = flashqla::PpuAiuLoad<
      32 * 32 * 16, typename fq::ElementTraits<Element>::CuteType, /*Trans=*/false,
      /*CUBE_H=*/32, /*CUBE_W=*/32, /*Swzl=*/true>;
  cute::AiuDesc desc;
  desc.init(reinterpret_cast<const uint8_t*>(gmem), /*h=*/rows, /*w=*/Width,
            /*stride_w=*/static_cast<int>(row_stride_elems));
  CUTE_UNROLL
  for (int cube = 0; cube < Width / 32; ++cube) {
    uint32_t dst_shared = static_cast<uint32_t>(
        __cvta_generic_to_shared(smem + cube * 32 * 32));
    AiuWriteCube::copy(reinterpret_cast<void*>(static_cast<uintptr_t>(dst_shared)),
                       reinterpret_cast<const void*>(gmem), desc,
                       /*coord_w=*/cube * 32, /*coord_h=*/0);
  }
#else
  (void)smem; (void)gmem; (void)row_stride_elems; (void)rows;
#endif
}

// Fast tc02 register-direct O^T [DV16, CS32] -> row-major [CS32, DV16] store:
// Uses __byte_perm for 1-op halfword repack and hoists full-chunk (actual==32)
// check out of per-row SIMT masks.
template <typename Element, typename TC>
__device__ __forceinline__ void folded_store_ot_direct(
    TC const& o_acc, Element* out, int64_t out_row_stride,
    int dv_base, int tidx, int actual) {
  const int lane = tidx & 31;
  const int warp = tidx >> 5;
  const int cs8 = lane >> 2;
  const int dv_pair = (lane & 3) * 2;
  const int src_lane0 = ((lane & 3) << 3) + (lane >> 3);
  const int src_lane1 = src_lane0 | 4;
  const uint32_t perm_sel = (lane & 4) ? 0x7632u : 0x5410u;
  cute::Tensor rO = cute::recast<float>(o_acc);

  Element* row0_ptr = out + (int64_t)cs8 * out_row_stride + (dv_base + warp * 16 + dv_pair);
  Element* row1_ptr = row0_ptr + (int64_t)8 * out_row_stride;

  CUTE_UNROLL
  for (int n = 0; n < 2; ++n) {
    uint32_t b_regs[4];
    CUTE_UNROLL
    for (int i = 0; i < 4; ++i) {
      const __ppu_bfloat162 p = PLA_FLOATS2BF162_RN(rO(2 * i, 0, n), rO(2 * i + 1, 0, n));
      const uint32_t c_reg = *reinterpret_cast<const uint32_t*>(&p);
      const uint32_t s0 = __shfl_sync(0xffffffffu, c_reg, src_lane0);
      const uint32_t s1 = __shfl_sync(0xffffffffu, c_reg, src_lane1);
      b_regs[i] = __byte_perm(s0, s1, perm_sel);
    }
    Element* p0 = row0_ptr + (int64_t)(n * 16) * out_row_stride;
    Element* p1 = row1_ptr + (int64_t)(n * 16) * out_row_stride;
    if (actual == FF_CS) {
      *reinterpret_cast<uint32_t*>(p0) = b_regs[0];
      *reinterpret_cast<uint32_t*>(p0 + 8) = b_regs[1];
      *reinterpret_cast<uint32_t*>(p1) = b_regs[2];
      *reinterpret_cast<uint32_t*>(p1 + 8) = b_regs[3];
    } else {
      const int cs0 = n * 16 + cs8;
      if (cs0 < actual) {
        *reinterpret_cast<uint32_t*>(p0) = b_regs[0];
        *reinterpret_cast<uint32_t*>(p0 + 8) = b_regs[1];
      }
      if (cs0 + 8 < actual) {
        *reinterpret_cast<uint32_t*>(p1) = b_regs[2];
        *reinterpret_cast<uint32_t*>(p1 + 8) = b_regs[3];
      }
    }
  }
}

// The first half of each coefficient tile is channel-major R. Output
// kernels also load M, while the transition kernel consumes R alone.
template <typename Element, bool StateOnly, int Width>
__device__ __forceinline__ void folded_load_tail(
    Element* Kd, Element* Vd, Element* Qd, Element* Ad, float* gd,
    const Element* q, const Element* k, const Element* v, const Element* a,
    const float* g, const float* beta, int Hg, int kv_head, int head,
    int64_t v_stride, int tokens, int v_offset, int start, int actual,
    bool zero_v) {
  const int64_t coeff_row = (int64_t)head * tokens + start;
  const int64_t qk_row = ((int64_t)start * Hg + kv_head) * FF_DK;
  if constexpr (!StateOnly)
    ff_aiu_swzl_write_kq_cs32<Element>(Qd, q + qk_row, Hg * FF_DK, actual);
  ff_aiu_swzl_write_kq_cs32<Element>(Kd, k + qk_row, Hg * FF_DK, actual);
  ff_aiu_load_2d_b16(reinterpret_cast<Element*>(gd), g + coeff_row,
                     2, actual, 4);
  if (!zero_v)
    ff_aiu_swzl_write_v_cs32<Element, Width>(
        Vd, v + (int64_t)start * v_stride + head * FF_DV + v_offset,
        v_stride, actual);
  ff_aiu_load_channel_major_r(Ad, a + coeff_row * FF_DK, actual);
  if constexpr (!StateOnly)
    ff_aiu_load_2d_b16(Ad + FF_CS * FF_DK,
                       reinterpret_cast<const Element*>(beta) + coeff_row * FF_CS,
                       FF_CS, actual, FF_CS * 2, FF_CS);
  ff_aiu_commit();
}

template <typename Element, int Hg, int Groups, bool StateOnly>
__device__ __forceinline__ void folded_preload_chunks(
    int n_chunks, int start, int first_slot, int seq_end, int warp, int lane,
    Element* Q_all, Element* K_all, Element* V_all, Element* A_all, float* g_all,
    const Element* q, const Element* k, const Element* v, const Element* a,
    const float* g, const float* beta, int kv_head, int head, int64_t v_stride,
    bool zero_v, int tokens, int v_offset) {
  constexpr int Width = 64 * Groups;
  constexpr int AElements = StateOnly ? FF_CS * FF_DK : FoldedAElements;
  for (int i = 0; i < n_chunks; ++i) {
    const int s = start + i * FF_CS;
    if (min(FF_CS, seq_end - s) < FF_CS) return;
    const int slot = (first_slot + i) % FF_NBUF;
    const int64_t coeff_row = (int64_t)head * tokens + s;
    const int64_t qk_row = ((int64_t)s * Hg + kv_head) * FF_DK;
    if constexpr (Groups == 1) {
      if (lane == 0) {
        if (warp == 0) {
          if constexpr (!StateOnly) {
            ff_aiu_swzl_write_kq_cs32<Element>(
                Q_all + slot * FF_KELEMS, q + qk_row, Hg * FF_DK, FF_CS);
          } else if (!zero_v) {
            ff_aiu_swzl_write_v_cs32<Element, Width>(
                V_all + slot * FF_CS * Width,
                v + (int64_t)s * v_stride + head * FF_DV + v_offset,
                v_stride, FF_CS);
          }
        } else if (warp == 1) {
          ff_aiu_swzl_write_kq_cs32<Element>(
              K_all + slot * FF_KELEMS, k + qk_row, Hg * FF_DK, FF_CS);
        } else if (warp == 2) {
          ff_aiu_load_channel_major_r(A_all + slot * AElements,
                                      a + coeff_row * FF_DK, FF_CS);
        } else {
          if constexpr (!StateOnly) {
            if (!zero_v)
              ff_aiu_swzl_write_v_cs32<Element, Width>(
                  V_all + slot * FF_CS * Width,
                  v + (int64_t)s * v_stride + head * FF_DV + v_offset,
                  v_stride, FF_CS);
            ff_aiu_load_2d_b16(A_all + slot * AElements + FF_CS * FF_DK,
                               reinterpret_cast<const Element*>(beta) + coeff_row * FF_CS,
                               FF_CS, FF_CS, FF_CS * 2);
          }
          ff_aiu_load_2d_b16(reinterpret_cast<Element*>(g_all + slot * FF_CS),
                             g + coeff_row, 2, FF_CS, 4);
        }
      }
    } else {
      constexpr int k_warp = 4, v_warp = 1, a_warp = 5, m_warp = 6, g_warp = 2;
      if (lane == 0) {
        if (!StateOnly && warp == 0)
          ff_aiu_swzl_write_kq_cs32<Element>(
              Q_all + slot * FF_KELEMS, q + qk_row, Hg * FF_DK, FF_CS);
        else if (warp == k_warp)
          ff_aiu_swzl_write_kq_cs32<Element>(
              K_all + slot * FF_KELEMS, k + qk_row, Hg * FF_DK, FF_CS);
        else if (!zero_v && warp == v_warp)
          ff_aiu_swzl_write_v_cs32<Element, Width>(
              V_all + slot * FF_CS * Width,
              v + (int64_t)s * v_stride + head * FF_DV + v_offset,
              v_stride, FF_CS);
        else if (warp == a_warp)
          ff_aiu_load_channel_major_r(A_all + slot * AElements,
                                      a + coeff_row * FF_DK, FF_CS);
        else if (!StateOnly && warp == m_warp)
          ff_aiu_load_2d_b16(A_all + slot * AElements + FF_CS * FF_DK,
                             reinterpret_cast<const Element*>(beta) + coeff_row * FF_CS,
                             FF_CS, FF_CS, FF_CS * 2);
        else if (warp == g_warp)
          ff_aiu_load_2d_b16(reinterpret_cast<Element*>(g_all + slot * FF_CS),
                             g + coeff_row, 2, FF_CS, 4);
      }
    }
    ff_aiu_commit();
  }
}

template <int H, int Groups, bool Prepare>
struct FoldedGeometry {
  using Smem = std::conditional_t<Prepare, FoldedStateSmemLayout<Groups>,
                                  FoldedForwardSmemLayout<Groups>>;
  static constexpr int VPitch = Groups * 64;
  static constexpr int AElements = Prepare ? FF_CS * FF_DK : FoldedAElements;
  static constexpr bool PrefetchAfterDrain = true;

  __device__ __forceinline__ static int dv_base(int prepare_task, int gid) {
    if constexpr (Prepare)
      return (prepare_task % (2 / Groups) + gid) * 64;
    if constexpr (Groups == 2)
      return gid * 64;
    return FF_DV == 64 ? 0 : (int(blockIdx.x) & 1) * 64;
  }

  __device__ __forceinline__ static int v_base(int gid) {
    return Groups == 2 ? gid * 64 : 0;
  }
};

__device__ __forceinline__ int folded_prepare_start(
    int start, int end, int requested, bool transition) {
  const int total = (end - start + FF_CS - 1) / FF_CS;
  const int chunks = min(max(requested, 0), total);
  if (transition && !(chunks > 0 && chunks == total)) return -1;
  return min(end, start + (total - chunks) * FF_CS);
}

template <typename Tensor, typename Coordinates>
__device__ __forceinline__ void folded_seed_state(
    Tensor& state, const Coordinates& coordinates, int dv_base, const float* seed,
    bool seed_k_last = true) {
  CUTE_UNROLL
  for (int m = 0; m < cute::size<1>(coordinates); ++m) {
    CUTE_UNROLL
    for (int n = 0; n < cute::size<2>(coordinates); ++n) {
      CUTE_UNROLL
      for (int vv = 0; vv < cute::size<0>(coordinates); ++vv) {
        const auto coord = coordinates(vv, m, n);
        const int dv = dv_base + cute::get<0>(coord);
        const int dk = cute::get<1>(coord);
        state(vv, m, n) = seed_k_last ? seed[dv * FF_DK + dk] : seed[dk * FF_DV + dv];
      }
    }
  }
}

template <typename Tensor, typename Coordinates>
__device__ __forceinline__ void folded_transition_state(
    Tensor& state, const Coordinates& coordinates, int dv_base) {
  CUTE_UNROLL
  for (int m = 0; m < cute::size<1>(coordinates); ++m) {
    CUTE_UNROLL
    for (int n = 0; n < cute::size<2>(coordinates); ++n) {
      CUTE_UNROLL
      for (int vv = 0; vv < cute::size<0>(coordinates); ++vv) {
        const auto coord = coordinates(vv, m, n);
        state(vv, m, n) =
            cute::get<1>(coord) == dv_base + cute::get<0>(coord) ? 1.0f : 0.0f;
      }
    }
  }
}

template <typename StateElement>
__device__ __forceinline__ void folded_store_prepared(
    StateElement* output, float* seed, int64_t pool_base, int local, float value) {
  if (seed != nullptr)
    seed[local] = value;
  else
    fq::state_from_f32(output[pool_base + local], value);
}

__device__ __forceinline__ void folded_pad_gates(float* gates, int actual, int tx) {
  if (actual < FF_CS) {
    if (tx < FF_CS && tx >= actual) gates[tx] = gates[actual - 1];
    __syncthreads();
  }
}

template <typename Element, bool Prepare>
__device__ __forceinline__ float folded_residual(
    const Element* values, int index, float gate, float u, bool transition) {
  float residual = fq::element_to_float<Element>(values[index]) - gate * u;
  if constexpr (Prepare) {
    if (transition) residual = -gate * u;
  }
  return residual;
}

template <typename Element, bool Prepare, typename State, typename Output>
__device__ __forceinline__ void folded_update(
    const uint32_t lhs[FF_CS / 16][1][4], const Element* coefficients,
    int lane, int group, State& state, Output& output) {
  if (((lane / 32 + group) & 1) != 0)
    ff_gemm_regA_ktB_m4_acc<Element, State, true, false>(lhs, coefficients, lane, state);
  else
    ff_gemm_regA_ktB_m4_acc<Element, State, false, false>(lhs, coefficients, lane, state);
  if constexpr (!Prepare)
    ff_gemm_regA_swzlB_m4<FF_CS, FF_CS, Element>(
        lhs, coefficients + FF_CS * FF_DK, lane, output, /*clear_acc=*/false);
}

__device__ __forceinline__ int64_t folded_m_offset(int begin, int head, int col,
                                                   int tokens, int heads) {
  return (int64_t)tokens * heads * FF_DK + ((int64_t)head * tokens + begin) * 32 +
         col;
}
__device__ __forceinline__ int64_t folded_g_offset(int begin, int head,
                                                   int tokens, int heads) {
  return (int64_t)tokens * heads * (FF_DK + FF_CS) + ((int64_t)head * tokens + begin) * 2;
}

// Each lane owns one D64 key. A stable partition puts repaired keys first
// without a separate compaction kernel or a host read. Invert the rank
// with a second ballot so every warp in this CTA chooses the same key.
__device__ __forceinline__ int d64_key_for_slot(int slot, const int *flags, bool &repair,
                                                bool forward = false) {
  const int lane = threadIdx.x % 32;
  const bool hit = flags[lane] != 0;
  const unsigned bits = __ballot_sync(0xffffffffu, hit);
  const int count = __popc(bits);
  const int before = __popc(bits & ((1u << lane) - 1));
  const int rank = hit ? before : count + lane - before;
  // On TC02 a lone group of four long-lived FP32 CTAs finishes sooner
  // in the middle of the forward grid. The coefficient grids stay dense.
  if (forward && count == 1) slot ^= 16;
  repair = slot < count;
  return __ffs(__ballot_sync(0xffffffffu, rank == slot)) - 1;
}

template <int Groups, int StaticH = 0, int StaticHg = 0>
__global__ void __launch_bounds__(128 * Groups, 2)
gdn_folded_grouped_kernel_gen(
    const FoldE *q, const FoldE *k, const FoldE *a,
    const float *beta, const float *g, FoldE *coefficients,
    const int *cu_or_repair, const int *chunks,
    int count, int tokens, float scale, int heads, int qk_heads) {
  constexpr int C = FF_CS, D = FF_DK;
  const int H = StaticH ? StaticH : heads;
  const int Hg = StaticHg ? StaticHg : qk_heads;
  const int ratio = H / Hg;
  const int tiles = ratio / Groups;
  const int tasks_per_chunk = Hg * tiles;
  // For D64 keep CTAs for the same key together. Visit keys in reverse
  // order here and forward order in the subsequent FP32 producer.
  const int task = blockIdx.x;
  const int chunk = task / (D == 64 ? tiles : tasks_per_chunk);
  if (chunk >= count)
    return;
  const int rem = D == 64 ? task % tiles : task - chunk * tasks_per_chunk;
  int key_head, tile_idx;
  if constexpr (D == 64) {
    bool repair;
    key_head = d64_key_for_slot(Hg - 1 - int(blockIdx.y), cu_or_repair, repair);
    if (repair) return;
    tile_idx = rem;
  } else {
    key_head = rem / tiles;
    tile_idx = rem - key_head * tiles;
  }
  const int* cu = cu_or_repair;
  const int seq = chunks ? chunks[chunk * 2] : 0;
  const int ci = chunks ? chunks[chunk * 2 + 1] : chunk;
  // D64 dispatches here only for a single sequence of complete tiles.
  const int begin = D == 64 ? ci * C : cu[seq] + ci * C;
  const int actual = D == 64 ? C : min(C, cu[seq + 1] - begin);
  if (actual <= 0)
    return;
  const int group = threadIdx.x / 128;
  const int tid = threadIdx.x % 128;
  const int head = key_head * ratio + tile_idx * Groups + group;
  __shared__ __align__(16) FoldE kb[C * D], qb[C * D], ab[Groups * C * C],
      ag[Groups * C * C], pg[Groups * C * C];
  __shared__ float qk[C * C], gates[Groups * C], bets[Groups * C],
      reverse[Groups * C];
  FoldE *ai = ab + group * C * C;
  FoldE *agi = ag + group * C * C;
  FoldE *pgi = pg + group * C * C;
  float *gs = gates + group * C;
  float *bs = bets + group * C;
  float *rs = reverse + group * C;
  if (threadIdx.x == 0) {
    ff_aiu_swzl_write_kq_cs32<FoldE>(
        kb, k + (int64_t)begin * Hg * D + key_head * D, Hg * D, actual);
    ff_aiu_swzl_write_kq_cs32<FoldE>(
        qb, q + (int64_t)begin * Hg * D + key_head * D, Hg * D, actual);
  }
  if (tid == 0)
    ff_aiu_load_2d_b16(
        ai, a + (int64_t)begin * H * C + head * C, C, actual, H * C * 2, C);
  ff_aiu_commit();
  if (tid < C) {
    gs[tid] = tid < actual ? g[(int64_t)(begin + tid) * H + head] : 0.0f;
    bs[tid] = tid < actual ? beta[(int64_t)(begin + tid) * H + head] : 0.0f;
  }
  ff_aiu_wait_group<0>();
  __syncthreads();
  using Mma = flashqla::TiledMmaM32T<FoldE>;
  Mma mma;
  auto thr = mma.get_thread_slice(tid);
  if (group == 0) {
    auto acc = flashqla::make_acc<C, C, Mma, FoldE>(tid);
    flashqla::flashqla_gemm_ss_swzlAB_m32<C, C, D, decltype(acc), FoldE>(
        qb, kb, tid, acc);
    flashqla::store_acc_to_smem_fp32<Mma>(acc, qk, C, C, C, tid);
  }
  __syncthreads();
  if (tid < C)
    rs[tid] = exp2f((gs[actual - 1] - gs[tid]) * FF_LOG2E);
  CUTE_UNROLL
  for (int step = 0; step < C * C / 128; ++step) {
    // Eight adjacent columns per lane group avoid the transposed store
    // conflict when the two D64 groups share a CTA.
    const int z = D == 64
        ? (tid % 8) + (tid / 8) * C + (step % 4) * 8 + (step / 4) * 16 * C
        : tid + step * 128;
    const int row = z / C, col = z % C;
    float av = 0.0f, pv = 0.0f;
    if (row >= col && row < actual && col < actual) {
      const float r = exp2f((gs[row] - gs[col]) * FF_LOG2E);
      av = flashqla::element_to_float<FoldE>(ai[z]) * r * bs[col];
      pv = scale * r * qk[z];
    }
    auto ag_native = flashqla::make_smem_swzA_cs32<C, C>(agi);
    auto pg_native = flashqla::make_smem_swzA_cs32<C, C>(pgi);
    ag_native(col, row) = typename flashqla::ElementTraits<FoldE>::CuteType(av);
    pg_native(row, col) = typename flashqla::ElementTraits<FoldE>::CuteType(pv);
  }
  __syncthreads();
  {
    constexpr int TileD = D == 64 ? D : D / 4;
    auto sa = flashqla::make_smem_tensor_h<C, C>(ai);
    auto sat = flashqla::transpose_tensor(sa);
    auto coords = thr.partition_C(cute::make_identity_tensor(
        cute::make_shape(cute::Int<TileD>{}, cute::Int<C>{})));
    auto acc = flashqla::make_acc<TileD, C, Mma, FoldE>(tid);
    const int64_t base = ((int64_t)head * tokens + begin) * D;
    #pragma unroll 1
    for (int q_idx = 0; q_idx < D / TileD; ++q_idx) {
      cute::clear(acc);
      flashqla::flashqla_gemm_ss_swzlA_trans_acc_m32<TileD, C, decltype(sat),
                                                     decltype(acc), FoldE>(
          kb + q_idx * (TileD * C), sat, tid, acc);
      auto rr = cute::recast<float>(acc);
      const int dk_base = q_idx * TileD;
      CUTE_UNROLL
      for (int m = 0; m < cute::size<1>(coords); ++m) {
        CUTE_UNROLL
        for (int n = 0; n < cute::size<2>(coords); ++n) {
          CUTE_UNROLL
          for (int j = 0; j < cute::size<0>(coords); j += 2) {
            const auto xy0 = coords(j, m, n), xy1 = coords(j + 1, m, n);
            const int dk0 = dk_base + cute::get<0>(xy0), cs0 = cute::get<1>(xy0);
            const int dk1 = dk_base + cute::get<0>(xy1), cs1 = cute::get<1>(xy1);
            const FoldE x0 = flashqla::float_to_element<FoldE>(
                rr(j, m, n) * bs[cs0] * rs[cs0]);
            const FoldE x1 = flashqla::float_to_element<FoldE>(
                rr(j + 1, m, n) * bs[cs1] * rs[cs1]);
            if (actual == C) {
              const uint32_t pair = flashqla::pack_b16x2_u32(
                  flashqla::element_bits16<FoldE>(x0),
                  flashqla::element_bits16<FoldE>(x1));
              *reinterpret_cast<uint32_t *>(coefficients + base + dk0 * C + cs0) =
                  pair;
            } else {
              if (cs0 < actual)
                coefficients[base + dk0 * actual + cs0] = x0;
              if (cs1 < actual)
                coefficients[base + dk1 * actual + cs1] = x1;
            }
          }
        }
      }
    }
  }
  {
    auto acc = flashqla::make_acc<C, C, Mma, FoldE>(tid);
    flashqla::flashqla_gemm_ss_swzlAB_m32<C, C, C, decltype(acc), FoldE>(
        pgi, agi, tid, acc);
    auto coords = thr.partition_C(cute::make_identity_tensor(
        cute::make_shape(cute::Int<C>{}, cute::Int<C>{})));
    auto rm = cute::recast<float>(acc);
    const int64_t base = folded_m_offset(begin, head, 0, tokens, H);
    CUTE_UNROLL
    for (int m = 0; m < cute::size<1>(coords); ++m) {
      CUTE_UNROLL
      for (int n = 0; n < cute::size<2>(coords); ++n) {
        CUTE_UNROLL
        for (int j = 0; j < cute::size<0>(coords); j += 2) {
          const auto xy = coords(j, m, n);
          const int row = cute::get<0>(xy), col = cute::get<1>(xy);
          if (row < actual) {
            const auto offset = fq::SmemLayoutSwzA_cs32<C, C>{}(
                cute::make_coord(row, col));
            *reinterpret_cast<__ppu_bfloat162 *>(coefficients + base + offset) =
                PLA_FLOATS2BF162_RN(rm(j, m, n), rm(j + 1, m, n));
          }
        }
      }
    }
  }
  const int row = tid;
  if (row < actual)
    *reinterpret_cast<float *>(
        coefficients + folded_g_offset(begin + row, head, tokens, H)) =
        exp2f(gs[row] * FF_LOG2E);
}

template <typename Element>
__forceinline__ __device__ void
folded_load_k_cube(Element *smem, const Element *gmem, int row_stride_elems,
                   int rows, int cube) {
#if defined(__HGGC_ARCH__)
  using AiuWriteCube =
      flashqla::PpuAiuLoad<32 * 32 * 16,
                           typename fq::ElementTraits<Element>::CuteType,
                           /*Trans=*/false,
                           /*CUBE_H=*/32, /*CUBE_W=*/32, /*Swzl=*/true>;
  cute::AiuDesc desc;
  desc.init(reinterpret_cast<const uint8_t *>(gmem), /*h=*/rows, /*w=*/FF_DK,
            /*stride_w=*/row_stride_elems);
  uint32_t dst_shared =
      static_cast<uint32_t>(__cvta_generic_to_shared(smem + cube * 32 * 32));
  AiuWriteCube::copy(
      reinterpret_cast<void *>(static_cast<uintptr_t>(dst_shared)),
      reinterpret_cast<const void *>(gmem), desc,
      /*coord_w=*/cube * 32, /*coord_h=*/0);
#else
  (void)smem;
  (void)gmem;
  (void)row_stride_elems;
  (void)rows;
  (void)cube;
#endif
}

__device__ __forceinline__ void kkt_block16_gemm(const float *a, const float *b,
                                                 float *out, int lane) {
  using namespace cute;
  auto mma = make_tiled_mma(MMA_Atom<PPU0015_16x16x8_F32F32F32F32_TN>{},
                            Layout<Shape<_1, _1, _1>>{}, Tile<_16, _16, _8>{});
  auto thr = mma.get_slice(lane);
  auto ta = make_tensor(make_smem_ptr(a),
                        Layout<Shape<_16, _16>, Stride<Int<20>, _1>>{});
  auto tb = make_tensor(make_smem_ptr(b),
                        Layout<Shape<_16, _16>, Stride<_1, Int<20>>>{});
  auto tc = make_tensor(make_smem_ptr(out),
                        Layout<Shape<_16, _16>, Stride<Int<20>, _1>>{});
  auto acc = thr.make_fragment_C(thr.partition_C(tc));
  clear(acc);
  CUTE_UNROLL
  for (int i = 0; i < 2; ++i) {
    auto aa = local_tile(ta, Shape<_16, _8>{}, make_coord(0, i));
    auto bb = local_tile(tb, Shape<_16, _8>{}, make_coord(0, i));
    auto ra = thr.partition_fragment_A(aa), rb = thr.partition_fragment_B(bb);
    copy(AutoVectorizingCopy{}, thr.partition_A(aa), ra);
    copy(AutoVectorizingCopy{}, thr.partition_B(bb), rb);
    gemm(thr, ra, rb, acc);
  }
  // All source elements were consumed before these stores. Alias with either
  // input is allowed; one warp owns the complete tile and synchronizes here.
  copy(AutoVectorizingCopy{}, acc, thr.partition_C(tc));
  __syncwarp();
}

// Compute A1 * (diag(beta1) * Gram10) directly. The two K=8 steps
// use the same reduction order as kkt_block16_gemm. Each lane supplies
// two rows from each half of the B fragment, with beta in lanes 16..31.
__device__ __forceinline__ void kkt_scaled_cross_d64(
    const float *a1, const float *gram, float beta, float *out, int lane) {
  constexpr int C = 32, LD = 20;
  const int m = lane / 4, n = lane % 4;
  float acc[8] = {};
  CUTE_UNROLL
  for (int offset = 0; offset < 16; offset += 8) {
    const int k = offset + n;
    const float lo = __shfl_sync(0xffffffffu, beta, 16 + k);
    const float hi = __shfl_sync(0xffffffffu, beta, 20 + k);
    cute::PPU0015_16x16x8_F32F32F32F32_TN::fma(
        acc[0], acc[1], acc[2], acc[3], acc[4], acc[5], acc[6], acc[7],
        __float_as_uint(a1[m * LD + k]), __float_as_uint(a1[(m + 8) * LD + k]),
        __float_as_uint(a1[m * LD + k + 4]), __float_as_uint(a1[(m + 8) * LD + k + 4]),
        __float_as_uint(gram[(k + 16) * C + m] * lo), __float_as_uint(gram[(k + 20) * C + m] * hi),
        __float_as_uint(gram[(k + 16) * C + m + 8] * lo),
        __float_as_uint(gram[(k + 20) * C + m + 8] * hi),
        acc[0], acc[1], acc[2], acc[3], acc[4], acc[5], acc[6], acc[7]);
  }
  CUTE_UNROLL
  for (int i = 0; i < 8; ++i)
    out[(m + 8 * ((i / 2) % 2)) * LD + 2 * n + i % 2 + 8 * (i / 4)] = acc[i];
  __syncwarp();
}

template <int Groups, bool FullTiles = false>
__device__ __forceinline__ void folded_kkt_body(
    __ppu_bfloat16 *output, const __ppu_bfloat16 *k,
    const float *beta, const int *cu, const int *chunks,
    int count, int tokens, int heads, int qk_heads, int *parallel = nullptr) {
  using E = __ppu_bfloat16;
  constexpr int C = 32, D = FF_DK, LD = 20;
  constexpr int WorkBytes = 3 * 16 * LD * sizeof(float);
  const int ratio = heads / qk_heads;
  const int tiles = ratio / Groups;
  const int tasks_per_chunk = qk_heads * tiles;
  const int task = blockIdx.x;
  const int chunk = task / tasks_per_chunk;
  if (chunk >= count)
    return;
  const int rem = task - chunk * tasks_per_chunk;
  const int key_head = rem / tiles;
  const int tile_idx = rem - key_head * tiles;
  const int seq = chunks ? chunks[2 * chunk] : 0;
  const int ci = chunks ? chunks[2 * chunk + 1] : chunk;
  const int begin = D == 64 ? ci * C : cu[seq] + ci * C;
  const int actual = FullTiles ? C : min(C, (D == 64 ? tokens : cu[seq + 1]) - begin);
  if (actual <= 0)
    return;
  const int tx = threadIdx.x, warp = tx / 32, lane = tx % 32;
  extern __shared__ __align__(16) char storage[];
  E *kb = reinterpret_cast<E *>(storage);
  float *gram = reinterpret_cast<float *>(storage + C * D * 2);
  const int head = key_head * ratio + tile_idx * Groups + warp;
  float early_beta = 0.f;
  if constexpr (D == 64) {
    static_assert(Groups == 4);
    if (lane < actual) early_beta = beta[(int64_t)(begin + lane) * heads + head];
  }
  if (lane == 0 && warp < D / C) {
    const E *source = k + (int64_t)begin * qk_heads * D + key_head * D;
    folded_load_k_cube<E>(kb, source, qk_heads * D, actual, warp);
  }
  ff_aiu_commit();
  ff_aiu_wait_group<0>();
  __syncthreads();
  if (warp != 2) {
    auto acc = fq::make_acc<C, C, fq::TiledMmaM32T<E>, E>(tx);
    fq::flashqla_gemm_ss_swzlAB_m32<C, C, D, decltype(acc), E>(kb, kb, tx, acc);
    fq::store_acc_to_smem_fp32<fq::TiledMmaM32T<E>>(acc, gram, C, C, C, tx);
  }
  __syncthreads();
  if constexpr (D == 64) {
    // Near-collinear runs can amplify BF16 cancellation in R. The lower
    // triangle is already resident. The scan cleared the per-key flags.
    if (warp == 0) {
      // Look back up to four rows. Adjacent pairs alone miss alternating
      // directions. Require a run so isolated similar tokens stay cheap.
      bool aligned = false;
      CUTE_UNROLL
      for (int lag = 1; lag <= 4; ++lag) {
        if (lane >= lag && lane < actual)
          aligned |= fabsf(gram[lane * C + lane - lag]) > 0.97f;
      }
      const unsigned mask = __ballot_sync(0xffffffffu, aligned);
      if (lane == 0 && (mask & (mask >> 1) & (mask >> 2)))
        atomicExch(parallel + key_head, 1);
    }
  }
  if (warp >= Groups)
    return;
  // After the Gram product, the K tile can hold one 16x16 workspace
  // per 64 channels. Keep the FP32 Gram matrix live for all four warps.
  constexpr int Reuse = D / 64;
  float *work = reinterpret_cast<float *>(
      storage + (warp < Reuse ? warp * WorkBytes
          : C * D * 2 + C * C * 4 + (warp - Reuse) * WorkBytes));
  float *a0 = work;
  float *a1 = a0 + 16 * LD;
  float *cross = a1 + 16 * LD;
  const int half = lane / 16, col = lane % 16;
  float *diagonal = half ? a1 : a0;
  if constexpr (D == 64) {
    // Keep one partial sum per remaining row in registers. Resolving the
    // column at compile time avoids dynamic indexing into a 16-float array.
    // Every dot product still accumulates in ascending column order.
    float sums[16] = {};
    cute::for_each(cute::make_seq<16>{}, [&](auto I) {
      constexpr int row = decltype(I)::value;
      // Each half-warp solves its own diagonal block. The row's beta
      // is already in the corresponding lane from the early load.
      const float b = __shfl_sync(0xffffffffu, early_beta, row, 16);
      const float x = col == row ? 1.f : (col < row ? -b * sums[row] : 0.f);
      diagonal[row * LD + col] = x;
      CUTE_UNROLL
      for (int j = row + 1; j < 16; ++j)
        sums[j] = fmaf(gram[(half * 16 + j) * C + half * 16 + row], x, sums[j]);
    });
  } else {
    diagonal[col * LD + 16] =
        lane < actual ? beta[(int64_t)(begin + lane) * heads + head] : 0.f;
    __syncwarp();
    float column[16];
    CUTE_UNROLL
    for (int i = 0; i < 16; ++i)
      column[i] = 0.f;
    CUTE_UNROLL
    for (int row = 0; row < 16; ++row) {
      float sum = 0.f;
      CUTE_UNROLL
      for (int j = 0; j < row; ++j)
        sum += gram[(half * 16 + row) * C + half * 16 + j] * column[j];
      column[row] =
          col == row ? 1.f : (col < row ? -diagonal[row * LD + 16] * sum : 0.f);
      diagonal[row * LD + col] = column[row];
    }
  }
  __syncwarp();
  if (actual > 16) {
    if constexpr (D == 64) {
      kkt_scaled_cross_d64(a1, gram, early_beta, cross, lane);
    } else {
      for (int i = lane; i < 256; i += 32) {
        const int row = i / 16, c = i % 16;
        cross[row * LD + c] = gram[(row + 16) * C + c] * a1[row * LD + 16];
      }
      __syncwarp();
      kkt_block16_gemm(a1, cross, cross, lane);
    }
    kkt_block16_gemm(cross, a0, cross, lane);
  }
  struct alignas(16) Bf16x8 {
    __ppu_bfloat162 a, b, c, d;
  };
  // For complete D64 tiles each warp writes one quadrant at a time.
  // Source selection, sign and zero fill are constant for the warp.
  if constexpr (FullTiles) {
    static_assert(!FullTiles || D == 64);
    CUTE_UNROLL
    for (int i = 0; i < 4; ++i) {
      const int row = (i / 2) * 16 + lane / 2;
      const int c8 = (i % 2) * 16 + (lane % 2) * 8;
      float4 lo{}, hi{};
      if (i != 1) {
        const float *src = (i == 0 ? a0 : (i == 2 ? cross : a1))
                         + (lane / 2) * LD + (lane % 2) * 8;
        const auto *v = reinterpret_cast<const float4 *>(src);
        lo = v[0];
        hi = v[1];
        if (i == 2) {
          lo = {-lo.x, -lo.y, -lo.z, -lo.w};
          hi = {-hi.x, -hi.y, -hi.z, -hi.w};
        }
      }
      const int64_t offset = ((int64_t)(begin + row) * heads + head) * C + c8;
      *reinterpret_cast<Bf16x8 *>(output + offset) =
          {PLA_FLOATS2BF162_RN(lo.x, lo.y), PLA_FLOATS2BF162_RN(lo.z, lo.w),
           PLA_FLOATS2BF162_RN(hi.x, hi.y), PLA_FLOATS2BF162_RN(hi.z, hi.w)};
    }
    return;
  }
  for (int vec = lane; vec < actual * (C / 8); vec += 32) {
    const int row = vec / (C / 8), c8 = 8 * (vec % (C / 8));
    if (begin + row >= tokens)
      continue;
    const bool negate = row >= 16 && c8 < 16;
    const float *src = nullptr;
    if (row < 16 && c8 < 16)
      src = a0 + row * LD + c8;
    else if (row >= 16 && c8 >= 16)
      src = a1 + (row - 16) * LD + c8 - 16;
    else if (negate)
      src = cross + (row - 16) * LD + c8;
    float4 lo{0.f, 0.f, 0.f, 0.f}, hi{0.f, 0.f, 0.f, 0.f};
    if (src != nullptr) {
      const auto *chunks4 = reinterpret_cast<const float4 *>(src);
      lo = chunks4[0];
      hi = chunks4[1];
      if (negate) {
        lo = {-lo.x, -lo.y, -lo.z, -lo.w};
        hi = {-hi.x, -hi.y, -hi.z, -hi.w};
      }
    }
    const int64_t offset = ((int64_t)(begin + row) * heads + head) * C + c8;
    *reinterpret_cast<Bf16x8 *>(output + offset) =
        {PLA_FLOATS2BF162_RN(lo.x, lo.y), PLA_FLOATS2BF162_RN(lo.z, lo.w),
         PLA_FLOATS2BF162_RN(hi.x, hi.y), PLA_FLOATS2BF162_RN(hi.z, hi.w)};
  }
}
#else
// Register the same kernel in both images. Only TC02 dispatches it.
template <int Groups, int StaticH = 0, int StaticHg = 0>
__global__ void gdn_folded_grouped_kernel_gen(
    const __ppu_bfloat16*, const __ppu_bfloat16*, const __ppu_bfloat16*,
    const float*, const float*, __ppu_bfloat16*, const int*, const int*,
    int, int, float, int, int) {}
#endif  // FLASHQLA_ARCH_150
