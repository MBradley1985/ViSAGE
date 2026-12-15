"""numpy, or CuPy on a CUDA GPU: the photometry's heavy arrays on either.

Synthetic photometry is array arithmetic over galaxies x wavelengths
(star-formation-history bins times SSP spectra, dust, filters): the same
code runs on numpy on any machine and on CuPy, numpy's GPU twin, on a node
with an NVIDIA GPU, with the same results.  The GPU is used only when asked
for (VISAGE_GPU=1) and CuPy and a CUDA device are there; otherwise numpy.
"""

from __future__ import annotations

import os

import numpy as np

_CUPY: list = []  # [module or None], filled on first use


def gpu():
    """The CuPy module when VISAGE_GPU=1 and a CUDA GPU can be used; else
    None (numpy)."""
    if os.environ.get("VISAGE_GPU", "").lower() not in ("1", "true", "yes"):
        return None
    if not _CUPY:
        try:
            import cupy

            cupy.cuda.runtime.getDeviceCount()
            _CUPY.append(cupy)
        except Exception:
            _CUPY.append(None)
    return _CUPY[0]


def _on_gpu(a) -> bool:
    return type(a).__module__.split(".")[0] == "cupy"


def module(*arrays):
    """The array module of `arrays`: CuPy if any of them is on the GPU."""
    for a in arrays:
        if _on_gpu(a):
            import cupy

            return cupy
    return np


def host(a):
    """`a` as a numpy array (copied back from the GPU if it is there)."""
    return a.get() if _on_gpu(a) else a
