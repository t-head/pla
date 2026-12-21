# SPDX-License-Identifier: Apache-2.0
"""Host metadata unavailable at post-convolution GDN entry points."""

import sys
from contextlib import contextmanager
from contextvars import ContextVar

_replay_conv = ContextVar("pla_replay_conv", default=None)


@contextmanager
def gdn_metadata(impl, activation, width, offsets=None, *, layout="k_last"):
    """Scope already available convolution parameters to a synchronous launch."""
    conv = f"hidden_act:{activation},conv_kdim:{width}"
    if impl == "replayssm":
        token = _replay_conv.set((conv, offsets))
        try:
            yield
        finally:
            _replay_conv.reset(token)
        return

    # The dispatch has already resolved the extension. Never load another
    # backend or require a new native ABI just for instrumentation.
    if impl == "flashqla":
        name = "pla.prefill.flashqla._C"
    elif layout == "v_last":
        name = "pla.decode.gdn.v_last._C"
    elif layout == "k_last":
        name = "pla.decode._C"
    else:
        yield
        return
    exchange = getattr(sys.modules.get(name), "_exchange_gdn_metadata", None)
    if exchange is None:
        yield
        return
    previous = exchange(conv, [] if offsets is None else offsets)
    try:
        yield
    finally:
        exchange(*previous)
