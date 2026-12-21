"""Shared alignment bounds for the 5 Hz training review grid."""


def aligned(i,ms):
    # First decoded frame at or after the target, allowing 1 ms rounding
    # and up to a quarter sample interval of camera timestamp jitter.
    return type(ms) is int and 99+200*i<=ms<=150+200*i
