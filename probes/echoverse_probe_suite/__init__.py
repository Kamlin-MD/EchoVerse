"""Frozen-encoder probe suite.

Importing the package puts this repository's ``src/`` at the front of the import
path, so ``echoverse_mae`` resolves to the checkout the probe run records in its
provenance rather than to an editable install elsewhere on the machine.
"""
import sys as _sys
from pathlib import Path as _Path

_SRC = str(_Path(__file__).resolve().parents[2] / "src")
if _SRC not in _sys.path:
    _sys.path.insert(0, _SRC)

__version__ = "0.1.0"
