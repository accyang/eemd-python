"""EMD, EEMD and CEEMD in Python.

For educational and academic purposes only. See LICENSE.txt and README.md.

    from eemd import emd, eemd, ceemd
    imfs = eemd(x, noise_level=0.2, ensemble=100)    # (num_imf, n), residue last
"""
from ._core import ceemd, eemd, emd

__version__ = "1.0.1"
__all__ = ["emd", "eemd", "ceemd"]
