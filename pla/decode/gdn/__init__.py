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

"""``pla.decode.gdn`` — Gated DeltaNet decode kernel families.

Sub-namespaces:

    pla.decode.gdn.v_last   v-last (V-major) layout, own extension

The k-last GDN kernels keep their historical home directly under
:mod:`pla.decode`; only the v-last family is namespaced here, because it is
built into a separate shared object.
"""

from .mega_fusion import (
    GDN_MEGA_FUSION_API_VERSION,
    GdnMegaFusionMode,
    GdnMegaFusionProjectionLayout,
    GdnMegaFusionTokenLayout,
    GdnMegaFusionLaunchResult,
    gdn_mega_fusion_forward_out,
    gdn_mega_fusion_is_available,
)

__all__ = [
    "GDN_MEGA_FUSION_API_VERSION", "GdnMegaFusionMode", "GdnMegaFusionProjectionLayout", "GdnMegaFusionTokenLayout",
    "GdnMegaFusionLaunchResult", "gdn_mega_fusion_forward_out", "gdn_mega_fusion_is_available",
]
