"""
one switch for every hand-written triton kernel (config `triton_kernels`).

off, each call site runs the pytorch code its kernel was checked against:
for debugging, and for the A side of an A/B. process wide, set before the
first step by the trainer and the inference loader. torch.compile guards on
it, so flipping it retraces compiled blocks.

adding a kernel: see "Triton kernels" in docs/architecture.md.
"""

_enabled = True


def set_triton_kernels(enabled: bool) -> None:
    global _enabled
    _enabled = enabled


def triton_kernels_enabled() -> bool:
    return _enabled
