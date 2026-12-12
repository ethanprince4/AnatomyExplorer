"""Atomic atlas cache writes and integrity checks for disposable derived arrays."""
import os
import tempfile
import zlib
from pathlib import Path

import numpy as np

from .load_control import checkpoint


def array_crc32(array):
    """Cover the entire numeric payload, including gaps between the store's SHA samples.

    Read C- or Fortran-contiguous arrays in physical order without copying the mapping.
    This is an accidental-corruption check, independent of file size/header and key checks.
    """
    raw = np.asarray(array).ravel(order="K").view(np.uint8)
    step = 4 << 20
    crc = 0
    for at in range(0, raw.size, step):
        checkpoint()
        crc = zlib.crc32(raw[at:at + step], crc)
    checkpoint()
    return crc


def save_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}-", suffix=".npz")
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            np.savez(stream, allow_pickle=False, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass


def format_matches(value, expected):
    """Cache versions must be scalar integers, never coercible strings/arrays."""
    value = np.asarray(value)
    return value.shape == () and value.dtype.kind in "iu" and int(value) == expected
