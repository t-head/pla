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

"""``pla.prefill.flashqla`` — FlashQLA PPU1.5 prefill forward.

Public surface:

``chunk_gated_delta_rule_fwd``
    End-to-end prefill pipeline (cumsum -> WY factor -> optional CP
    preprocessing -> fused forward). This is the entry point callers want.

``gdn_prefill_packed_qkv_fwd``
    GDN-specialized entry point that aliases convolution output laid out as
    ``[T, Q|K|V]`` instead of materializing three split tensors.

``prefill_graph_metadata``
    Keep a working set of warmup layouts through Graph capture on 39-CU tc02.

The individual kernels it composes (``fused_fwd``, ``chunk_local_cumsum``,
``get_warmup_chunks``, ``kkt_solve``, ``prepare_h``, ``correct_h0``) are
building blocks and live in :mod:`pla.prefill.flashqla.private`.
"""

from .ops import HAS_TC02_GDN64, chunk_gated_delta_rule_fwd, gdn_prefill_packed_qkv_fwd
from .private.metadata import prefill_graph_metadata

__all__ = [
    'HAS_TC02_GDN64',
    'chunk_gated_delta_rule_fwd',
    'gdn_prefill_packed_qkv_fwd',
    'prefill_graph_metadata',
]
