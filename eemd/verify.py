"""Compare this installation with stored reference results:  python -m eemd.verify

The reference results are for two synthetic signals, and are stored in the data folder.
Every difference should be exactly 0.
"""
import os
import sys

import numpy as np

from . import __version__, ceemd, eemd, emd
from ._core import _DATA, _MatlabNoise


def checks():
    """Yield (name, result of this package, reference result)."""
    with np.load(os.path.join(_DATA, "matlab_reference.npz")) as f:
        ref = {k: f[k] for k in f.files}
    sines, tones = ref["sines"], ref["tones"]
    yield "noise, 20,000 draws", _MatlabNoise().draw(1, 20000)[0], ref["noise"]
    yield "EMD    512 samples", emd(sines), ref["sines_emd"]
    yield "EEMD   512 samples, ensemble 1000", eemd(sines, 0.35, 1000), ref["sines_eemd"]
    yield "EEMD   511 samples, ensemble 100", eemd(sines[:-1], 0.35, 100), ref["sines511_eemd"]
    yield "CEEMD  511 samples, 100 pairs", ceemd(sines[:-1], 0.35, 100), ref["sines511_ceemd"]
    yield "EEMD   601 samples, ensemble 100", eemd(tones, 0.35, 100), ref["tones_eemd"]
    yield "CEEMD  601 samples, 100 pairs", ceemd(tones, 0.35, 100), ref["tones_ceemd"]


def main():
    print(f"eemd {__version__} compared with the reference results (largest absolute difference)")
    worst = 0.0
    for name, ours, reference in checks():
        diff = float(np.abs(ours - reference).max()) if ours.shape == reference.shape else float("inf")
        worst = max(worst, diff)
        print(f"  {'ok  ' if diff == 0 else 'DIFF'}  {name:36s} {diff:.1e}")
    print("Identical to the reference results." if worst == 0 else
          "NOT identical to the reference results on this computer. "
          "Please report this with your system details.")
    return 0 if worst == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
