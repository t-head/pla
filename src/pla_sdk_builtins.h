#pragma once

// PPU SDK 2.2 / 2.3 interface selection. When the compiler version macros are
// absent or incomplete, fall back to the 2.2 (old) names, matching this repo's
// historical behavior under non-HGCC preprocessing.
#if defined(__HGGCCC_VER_MAJOR__) && defined(__HGGCCC_VER_MINOR__) && \
    (__HGGCCC_VER_MAJOR__ > 2 || \
     (__HGGCCC_VER_MAJOR__ == 2 && __HGGCCC_VER_MINOR__ >= 3))
#define PLA_PPU_HAS_SDK_23_API 1
#else
#define PLA_PPU_HAS_SDK_23_API 0
#endif

// Variadic so braced initializers like {x, y} survive macro argument splitting.
#if PLA_PPU_HAS_SDK_23_API
#define PLA_BF1622FLOAT2(...)      __hg_bfloat1622float2(__VA_ARGS__)
#define PLA_BF162FLOAT(...)        __hg_bfloat162float(__VA_ARGS__)
#define PLA_FLOAT2BF16(...)        __hg_float2bfloat16(__VA_ARGS__)
#define PLA_FLOAT2BF16_RN(...)     __hg_float2bfloat16_rn(__VA_ARGS__)
#define PLA_FLOAT22BF162_RN(...)   __hg_float22bfloat162_rn(__VA_ARGS__)
#define PLA_FLOATS2BF162_RN(...)   __hg_floats2bfloat162_rn(__VA_ARGS__)
#define PLA_BF16_AS_USHORT(...)    __hg_bfloat16_as_ushort(__VA_ARGS__)
#define PLA_PIPE_COMMIT()          __hggc_pipeline_commit()
#define PLA_PIPE_WAIT_PRIOR(n)     __hggc_pipeline_wait_prior(n)
#define PLA_PIPE_MEMCPY_ASYNC(...) __hggc_pipeline_memcpy_async(__VA_ARGS__)
#define PLA_MBARRIER_INIT(b, c)    __hggc_mbarrier_init(b, c)
#else
#define PLA_BF1622FLOAT2(...)      __bfloat1622float2(__VA_ARGS__)
#define PLA_BF162FLOAT(...)        __bfloat162float(__VA_ARGS__)
#define PLA_FLOAT2BF16(...)        __float2bfloat16(__VA_ARGS__)
#define PLA_FLOAT2BF16_RN(...)     __float2bfloat16_rn(__VA_ARGS__)
#define PLA_FLOAT22BF162_RN(...)   __float22bfloat162_rn(__VA_ARGS__)
#define PLA_FLOATS2BF162_RN(...)   __floats2bfloat162_rn(__VA_ARGS__)
#define PLA_BF16_AS_USHORT(...)    __bfloat16_as_ushort(__VA_ARGS__)
#define PLA_PIPE_COMMIT()          __pipeline_commit()
#define PLA_PIPE_WAIT_PRIOR(n)     __pipeline_wait_prior(n)
#define PLA_PIPE_MEMCPY_ASYNC(...) __pipeline_memcpy_async(__VA_ARGS__)
#define PLA_MBARRIER_INIT(b, c)    __mbarrier_init(b, c)
#endif

// BF16 multiplication has the same SDK spelling on both releases.
#define PLA_BF16_MUL(...)  __hmul(__VA_ARGS__)
#define PLA_BF162_MUL(...) __hmul2(__VA_ARGS__)
