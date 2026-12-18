"""Hardware detection, precision selection and performance utilities."""

from orion.optimization.hardware import (
    HardwareInfo,
    autocast_dtype,
    configure_backends,
    detect_hardware,
    peak_tflops,
    select_precision,
)

__all__ = [
    "HardwareInfo",
    "autocast_dtype",
    "configure_backends",
    "detect_hardware",
    "peak_tflops",
    "select_precision",
]
