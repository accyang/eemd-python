# EEMD for Python

| | |
|---|---|
| Version | 1.0.1 |
| Released | 26 December 2026 |
| From | Laboratory of Precision Psychiatry, National Yang Ming Chiao Tung University and Taipei Veterans General Hospital — <https://precisionpsychiatry.org/> |
| Source | <https://github.com/accyang/eemd-python> |
| Web page | <https://precisionpsychiatry.org/tools/eemd-python/> |
| Licence | For educational and academic purposes only ([LICENSE.txt](LICENSE.txt)) |
| Cite as | See [How to cite](#how-to-cite) |

Empirical mode decomposition (EMD), ensemble EMD (EEMD) and complementary ensemble
EMD (CEEMD) for nonlinear and non-stationary signals.

This is a Python version of the fast MATLAB code by Yung-Hung Wang, described in Wang
et al. (2014). The MATLAB code relies on a compiled core. This version needs only
Python, with NumPy and Numba.

## Install

Python 3.9 or later. Download the
[latest release](https://github.com/accyang/eemd-python/releases/latest), unpack it,
and run in its folder:

```bash
pip install .
python -m eemd.verify
```

The first command also installs NumPy and Numba if they are missing. The second checks
your installation against stored reference results. Every difference should be 0.

## Use

```python
import numpy as np
from eemd import emd, eemd, ceemd

t = np.arange(1000) / 100
x = np.sin(2 * np.pi * t) + 0.5 * np.sin(2 * np.pi * 0.13 * t) + 0.1 * t

imfs = eemd(x, noise_level=0.2, ensemble=100)
imfs.shape      # (9, 1000): one row per mode, fastest first, residue last
```

| Function | What it does | Rows add up to `x` |
|---|---|---|
| `emd(x)` | one decomposition, no noise | exactly |
| `eemd(x)` | average over many copies of `x` with noise added | approximately |
| `ceemd(x)` | as `eemd`, with each noise both added and subtracted | exactly |

"Exactly" means to within rounding error.

| Parameter | MATLAB name | Default | Meaning |
|---|---|---|---|
| `x` | `Y` | required | One signal, at least 4 samples, no NaN |
| `noise_level` | `NoiseLevel` | 0.2 | Noise amplitude, as a fraction of the signal's standard deviation |
| `ensemble` | `NE` | 100 | Number of noise realisations; for `ceemd`, the number of +/− pairs |
| `num_imf` | `numImf` | floor(log2(n)) | Number of rows returned, including the residue |
| `max_sift` | `maxSift` | 10 | Sifting iterations per mode |
| `rng` | – | `None` | `None` uses MATLAB's noise; a `numpy.random.Generator` uses other noise |

In MATLAB, `noise_level` and `ensemble` have no default values.

**The noise is the same on every call**, as in the MATLAB code. Results are repeatable,
but two channels of equal length receive identical noise. For independent noise, share
one generator between the calls:

```python
rng = np.random.default_rng(7)
a = eemd(x1, rng=rng)
b = eemd(x2, rng=rng)
```

## How it is computed

Report these choices with your results, together with the settings you used.

- **Extrema** are samples strictly above, or strictly below, both neighbours. Flat tops
  and bottoms do not count.
- **Envelopes** are not-a-knot cubic splines through the maxima and through the minima,
  and through both ends of the signal. An end point is moved to the straight line
  through the two nearest extrema if that line lies outside the signal there. With a
  single extremum a parabola is used, and with none a straight line.
- **Sifting** always runs `max_sift` times per mode. There is no other stopping rule.
- **The number of rows** depends only on the length of the signal, unless you set
  `num_imf`.
- **The noise** is white and Gaussian.

## Limits

Tested with Python 3.12 on Windows and Linux (64-bit Intel). Other versions of Python,
macOS and ARM processors have not been tested.

These options of the MATLAB code are not included: clamped and natural splines, no or
mirror boundary treatment, uniform noise, and seeds other than 1.

## Speed

The first call after installation takes longer, because Numba compiles the code.
After that, with `ensemble=100` on one desktop computer:

| Samples | Time |
|---|---|
| 1,000 | 0.1 s |
| 10,000 | 1.5 s |
| 100,000 | 18 s |

## Origin and terms

The original MATLAB code (2013) is by Yung-Hung Wang, and was provided for educational
and academic purposes only.

The Python version (2026) is by Albert C. Yang, Laboratory of Precision Psychiatry.
Copyright 2026 National Yang Ming Chiao Tung University and Taipei Veterans General
Hospital. It is distributed on the same terms as the original. No open-source licence
is granted.

The original sifting core was distributed only as a compiled program. It was rewritten
in Python by studying the compiled program, and checked against its output. No file from
the original code is included here.

## How to cite

Please cite the paper on the fast algorithm:

1. Wang YH, Yeh CH, Young HWV, Hu K, Lo MT. On the computational complexity of the
   empirical mode decomposition algorithm. *Physica A*. 2014;400:159-167.
   [doi:10.1016/j.physa.2014.01.020](https://doi.org/10.1016/j.physa.2014.01.020)

The method you use:

2. EMD: Huang NE, Shen Z, Long SR, et al. The empirical mode decomposition and the
   Hilbert spectrum for nonlinear and non-stationary time series analysis. *Proc R Soc
   Lond A*. 1998;454(1971):903-995.
   [doi:10.1098/rspa.1998.0193](https://doi.org/10.1098/rspa.1998.0193)
3. EEMD: Wu Z, Huang NE. Ensemble empirical mode decomposition: a noise-assisted data
   analysis method. *Adv Adapt Data Anal*. 2009;1(1):1-41.
   [doi:10.1142/S1793536909000047](https://doi.org/10.1142/S1793536909000047)
4. CEEMD: Yeh JR, Shieh JS, Huang NE. Complementary ensemble empirical mode
   decomposition: a novel noise enhanced data analysis method. *Adv Adapt Data Anal*.
   2010;2(2):135-156.
   [doi:10.1142/S1793536910000422](https://doi.org/10.1142/S1793536910000422)

And the package, with its version, so that others can reproduce your analysis:

> Yang AC. EEMD for Python, version 1.0.1. Laboratory of Precision Psychiatry, National
> Yang Ming Chiao Tung University and Taipei Veterans General Hospital; 2026.
> https://precisionpsychiatry.org/tools/

A machine-readable citation is in [CITATION.cff](CITATION.cff).

## Contact

Questions and bug reports: <https://precisionpsychiatry.org/contact/>

## Contents

```
README.md  LICENSE.txt  CITATION.cff  CHANGELOG.md  pyproject.toml
eemd/      the package; its reference results are in eemd/data/
tests/     run with: pip install ".[test]", then python -m pytest
```
