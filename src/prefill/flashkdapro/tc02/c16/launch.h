// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include "prefill/flashkdapro/common/conditioned_api.h"

namespace flashkda {
int launch_ppukda_c16(const ConditionedArguments& args, hggcStream_t stream,
                      void* workspace, int tiles);
} // namespace flashkda
