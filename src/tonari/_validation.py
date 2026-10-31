from __future__ import annotations

from struct import pack, unpack


def positive_finite_cutoff(cutoff: float) -> bool:
    # A floating comparison may treat a positive subnormal as zero when the
    # caller has enabled DAZ. Validate the represented binary64 value instead.
    bits: int = unpack("=Q", pack("=d", cutoff))[0]
    return 0 < bits < 0x7FF0000000000000
