# SPDX-License-Identifier: Apache-2.0
"""Per-step acceptance fixups for paged state that a verify span advances.

A speculative verification forward packs ``[last_token, *drafts]`` per
drafting decode request, so any layer that keeps per-request state beyond the
attention K/V (PLE token context and convolution tail, QSA open-group raw
keys) ends the forward at the span-final depth. Once the target has verified
the drafts, requests that rejected one committed only ``committed_rows[i]``
rows. Layers register a fixup during the verify forward; the runner applies
them after acceptance (next to the GDN re-scan) and clears them every step.

GDN layers keep their own deferred-state path (``gdn_spec``); this registry
covers the other state kinds.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

Fixup = Callable[[Sequence[int]], None]

# Hybrid state families whose verify spans are staged and rolled back on a
# partial accept: GDN (gdn_spec) and Qwen4 (GDN + PLE/QSA, this module).
SPEC_STATE_FAMILIES = ("gdn", "qwen4")

_FIXUPS: list[Fixup] = []


def verify_request_indices(
    num_decode_requests: int, cu_seqlens: Sequence[int]
) -> list[int]:
    """Decode requests whose segment is a verify span (more than one row)."""
    return [
        i for i in range(num_decode_requests) if cu_seqlens[i + 1] - cu_seqlens[i] > 1
    ]


def register(fixup: Fixup) -> None:
    _FIXUPS.append(fixup)


def clear() -> None:
    _FIXUPS.clear()


def apply(committed_rows: Sequence[int]) -> bool:
    """Run and drop every registered fixup; return whether any ran."""
    fixups = list(_FIXUPS)
    _FIXUPS.clear()
    for fixup in fixups:
        fixup(committed_rows)
    return bool(fixups)
