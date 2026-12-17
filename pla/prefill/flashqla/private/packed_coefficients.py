"""Measured tc01 serial regions for independent coefficient preparation."""


def tc01_packed_coefficients_mode(
    major: int, minor: int, num_tokens: int, heads: int, key_heads: int,
    *, batch_size: int, indexed_state: bool, full_sequence: bool,
    force_cp: bool = False, group_override: bool = False, available: bool = True,
    split_cus: int = 0,
) -> int:
    """Return 0 for ordinary, 1 for short fused KKT, 2 for packed-only, 3 for split output."""
    if ((major, minor) != (8, 0) or batch_size != 1 or not indexed_state or
            not full_sequence or force_cp or group_override or not available):
        return 0
    # Two 64-column CTAs per V head. Extra launches need a long recurrence.
    # Once the split grid fills the device, favor the original schedule when
    # more than four V heads share each QK head. These are measured cutoffs.
    if (heads < split_cus and num_tokens // 32 >= 128 and
            (2 * heads < split_cus or heads <= 4 * key_heads)):
        # Two BF16 [32] coefficients and two FP32 scales per token/head,
        # plus a BF16 [128,128+32] snapshot per chunk/head. Limit to 2 GiB.
        chunks = (num_tokens + 31) // 32
        workspace = heads * (num_tokens * 136 + chunks * 128 * (128 + 32) * 2)
        if workspace <= 2 << 30:
            return 3
    if heads == 8 and key_heads in (2, 4) and 64 <= num_tokens <= 512:
        return 1
    # The six-process canonical and boundary sweeps qualify the long region.
    # Keep short sequences and lengths beyond the measured upper bound ordinary.
    if heads == 16 and key_heads == 2 and 1291 <= num_tokens <= 32768:
        return 2
    return 0
