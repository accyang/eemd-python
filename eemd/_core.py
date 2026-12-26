"""EMD, EEMD and CEEMD.

The order of the floating-point operations in the sifter matters: where two candidate
extrema are mathematically equal, the last bit decides which one is used, and the
slowest modes can change visibly. Please do not "simplify" expressions in this file
without running `python -m eemd.verify` afterwards.
"""
import math
import operator
import os
from fractions import Fraction

import numpy as np
from numba import njit

_DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


# ---------------------------------------------------------------------------
# Noise: MATLAB's randn('seed', 1), the stream eemd.m restarts on every call
# ---------------------------------------------------------------------------
# A Park-Miller generator feeds the Marsaglia polar method, which needs log().
# Every system rounds log() slightly differently, so it is computed here with
# plain arithmetic (double-double, atanh series) and gives the same bits anywhere.
# About 1 draw in 1,500 still differs from MATLAB in the last digit; those draws
# are listed in data/matlab_noise.npz, for the first 10 million.

_SEED_1_STATE = 65536
_ODD = [Fraction(1, 2 * k + 1) for k in range(24)]
_ODD_HI = np.array([float(f) for f in _ODD])
_ODD_LO = np.array([float(f - Fraction(float(f))) for f in _ODD])
_LN2_HI, _LN2_LO = 0.6931471805599453, 2.3190468138462996e-17


@njit(cache=True)
def _two_sum(a, b):
    s = a + b
    v = s - a
    return s, (a - (s - v)) + (b - v)


@njit(cache=True)
def _two_prod(a, b):
    p = a * b
    t = 134217729.0 * a
    ah = t - (t - a)
    al = a - ah
    t = 134217729.0 * b
    bh = t - (t - b)
    bl = b - bh
    return p, ((ah * bh - p) + ah * bl + al * bh) + al * bl


@njit(cache=True)
def _dd_mul(ah, al, bh, bl):
    p, e = _two_prod(ah, bh)
    e += ah * bl + al * bh
    s = p + e
    return s, e - (s - p)


@njit(cache=True)
def _dd_add(ah, al, bh, bl):
    s, e = _two_sum(ah, bh)
    t, f = _two_sum(al, bl)
    e += t
    u = s + e
    e = e - (u - s)
    e += f
    s = u + e
    return s, e - (s - u)


@njit(cache=True)
def _log(x):
    """log(x) for 0 < x < 1, the same on every platform."""
    m, e = math.frexp(x)
    if m < 0.7071067811865476:
        m *= 2.0
        e -= 1
    n = m - 1.0                                     # f = (m - 1) / (m + 1)
    dh, dl = _two_sum(m, 1.0)
    q = n / dh
    p, r = _two_prod(q, dh)
    q2 = (((n - p) - r) - q * dl) / dh
    fh = q + q2
    fl = q2 - (fh - q)
    zh, zl = _dd_mul(fh, fl, fh, fl)
    tail = 0.0                                      # small terms: double is enough
    for k in range(23, 7, -1):
        tail = tail * zh + _ODD_HI[k]
    sh, sl = tail, 0.0
    for k in range(7, -1, -1):
        sh, sl = _dd_mul(sh, sl, zh, zl)
        sh, sl = _dd_add(sh, sl, _ODD_HI[k], _ODD_LO[k])
    sh, sl = _dd_mul(sh, sl, 2.0 * fh, 2.0 * fl)
    ph, pl = _two_prod(float(e), _LN2_HI)
    pl += e * _LN2_LO
    ph, pl = _two_sum(ph, pl)
    sh, sl = _dd_add(ph, pl, sh, sl)
    return sh + sl


@njit(cache=True)
def _normals(count, state):
    out = np.empty(count)
    i = 0
    while i < count:
        state = (16807 * state) % 2147483647
        v1 = 2.0 * (state * (1.0 / 2147483647.0)) - 1.0
        state = (16807 * state) % 2147483647
        v2 = 2.0 * (state * (1.0 / 2147483647.0)) - 1.0
        s = v1 * v1 + v2 * v2
        if 0.0 < s < 1.0:
            out[i] = v1 * math.sqrt(-2.0 * _log(s) / s)
            i += 1
    return out, state


class _MatlabNoise:
    """Successive draws of randn('seed', 1); randn(...)."""

    _index = _value = None

    def __init__(self):
        self.state = np.int64(_SEED_1_STATE)
        self.position = 0
        if _MatlabNoise._index is None:
            with np.load(os.path.join(_DATA, "matlab_noise.npz")) as f:
                _MatlabNoise._value = f["value"]
                _MatlabNoise._index = f["index"].astype(np.int64)

    def draw(self, members, n):
        count = members * n
        z, self.state = _normals(count, self.state)
        a, b = np.searchsorted(self._index, [self.position, self.position + count])
        z[self._index[a:b] - self.position] = self._value[a:b]
        self.position += count
        return z.reshape(members, n)


# ---------------------------------------------------------------------------
# Sifting
# ---------------------------------------------------------------------------
@njit(cache=True)
def _envelope(x, idx, cnt, is_max, out):
    """Envelope through the extrema x[idx[:cnt]] plus both end points.

    4 or more knots: not-a-knot cubic spline, after moving each end point to the
    straight line through its two nearest extrema if that line lies outside it
    (modified linear extrapolation). 3 knots: parabola. 2 knots: straight line.
    """
    n = x.shape[0]
    m = cnt + 2
    tk = np.empty(m, np.int64)
    yk = np.empty(m)
    tk[0] = 0
    yk[0] = x[0]
    for k in range(cnt):
        tk[k + 1] = idx[k]
        yk[k + 1] = x[idx[k]]
    tk[m - 1] = n - 1
    yk[m - 1] = x[n - 1]

    if m >= 4:                                      # end points
        e1 = (yk[1] - yk[2]) / float(tk[1] - tk[2])
        e1 = e1 * float(tk[0] - tk[1]) + yk[1]
        e2 = (yk[m - 2] - yk[m - 3]) / float(tk[m - 2] - tk[m - 3])
        e2 = e2 * float(tk[m - 1] - tk[m - 2]) + yk[m - 2]
        if is_max:
            if e1 > yk[0]:
                yk[0] = e1
            if e2 > yk[m - 1]:
                yk[m - 1] = e2
        else:
            if yk[0] > e1:
                yk[0] = e1
            if yk[m - 1] > e2:
                yk[m - 1] = e2

    if m == 2:                                      # straight line
        sl = (yk[1] - yk[0]) / float(tk[1] - tk[0])
        for j in range(n):
            out[j] = float(j - tk[0]) * sl + yk[0]
        return

    if m == 3:                                      # parabola about the first knot
        a = float(tk[1] - tk[0])
        b = float(tk[2] - tk[0])
        d1 = yk[1] - yk[0]
        d2 = yk[2] - yk[0]
        t0 = (a / b) * d2
        bma = b - a
        c1 = (b / a) * d1
        c2 = d2 / b
        d1a = d1 / a
        c1 = c1 - t0
        inv = 1.0 / bma
        c2 = c2 - d1a
        c2 = c2 / bma
        c1 = c1 * inv
        for j in range(n):
            u = float(j - tk[0])
            out[j] = (u * c2 * u) + (u * c1 + yk[0])
        return

    # not-a-knot spline: solve for the second derivatives s
    N = m - 2
    C = np.empty(N)
    D = np.empty(N)
    h0i = tk[1] - tk[0]
    h1i = tk[2] - tk[1]
    h0 = float(h0i)
    h1 = float(h1i)
    q = (h0 * h0) / h1
    b0 = (h0 / h1) * float(h0i + h1i) + float(h0i + h1i) * 2.0
    C[0] = h1 - q
    g_next = ((yk[2] - yk[1]) * 6.0) / h1
    g_prev = ((yk[1] - yk[0]) * 6.0) / h0
    D[0] = g_next - g_prev
    C[0] = C[0] / b0
    D[0] = D[0] / b0
    g_prev = g_next
    hp_i = h1i
    for k in range(1, N - 1):
        hn_i = tk[k + 2] - tk[k + 1]
        g_next = ((yk[k + 2] - yk[k + 1]) * 6.0) / float(hn_i)
        den = float(hn_i + hp_i) * 2.0 - float(hp_i) * C[k - 1]
        rhs = g_next - g_prev
        inv = 1.0 / den
        C[k] = float(hn_i) * inv
        D[k] = (rhs - float(hp_i) * D[k - 1]) * inv
        g_prev = g_next
        hp_i = hn_i
    hl_i = tk[m - 1] - tk[m - 2]
    hm_i = hp_i
    hl = float(hl_i)
    hm = float(hm_i)
    g_last = ((yk[m - 1] - yk[m - 2]) * 6.0) / hl
    D[N - 1] = g_last - g_prev
    r2 = (hl * hl) / hm
    rq = hl / hm
    a_l = hm - r2
    b_l = rq * float(hl_i + hm_i) + float(hl_i + hm_i) * 2.0
    b_l = b_l - a_l * C[N - 2]
    inv = 1.0 / b_l
    D[N - 1] = (D[N - 1] - a_l * D[N - 2]) * inv
    s = np.empty(m)
    s[m - 2] = D[N - 1]
    for k in range(N - 2, -1, -1):
        s[k + 1] = D[k] - C[k] * s[k + 2]
    s[0] = (float(h0i + h1i) * s[1] - h0 * s[2]) * (1.0 / h1)
    s[m - 1] = (float(hl_i + hm_i) * s[m - 2] - hl * s[m - 3]) * (1.0 / hm)

    for i in range(m - 1):                          # evaluate
        hi = float(tk[i + 1] - tk[i])
        ih = 1.0 / hi
        A = ((s[i + 1] - s[i]) / 6.0) * ih
        B = s[i] * 0.5
        Cc = (yk[i + 1] - yk[i]) * ih - ((s[i] * 2.0 + s[i + 1]) * hi) / 6.0
        Dd = yk[i]
        j0 = tk[i]
        j1 = tk[i + 1] if i < m - 2 else tk[i + 1] + 1
        if i > 0:
            out[j0] = Dd
            j0 += 1
        for j in range(j0, j1):
            tau = float(j - tk[i])
            out[j] = ((tau * A + B) * tau + Cc) * tau + Dd


@njit(cache=True)
def _sift(x, U, L, mx, mn):
    n = x.shape[0]
    nmx = 0
    nmn = 0
    for j in range(1, n - 1):                       # strict extrema; plateaus ignored
        if x[j] > x[j - 1] and x[j] > x[j + 1]:
            mx[nmx] = j
            nmx += 1
        if x[j] < x[j - 1] and x[j] < x[j + 1]:
            mn[nmn] = j
            nmn += 1
    _envelope(x, mx, nmx, True, U)
    _envelope(x, mn, nmn, False, L)
    y = np.empty(n)
    for j in range(n):
        y[j] = x[j] - (U[j] + L[j]) * 0.5
    return y


@njit(cache=True)
def _emd(x, num_imf, max_sift):
    n = x.shape[0]
    out = np.zeros((num_imf, n))
    U = np.empty(n)
    L = np.empty(n)
    mx = np.empty(n, np.int64)
    mn = np.empty(n, np.int64)
    r = x.copy()
    for k in range(num_imf - 1):
        h = r.copy()
        for _ in range(max_sift):
            h = _sift(h, U, L, mx, mn)
        for j in range(n):
            out[k, j] = h[j]
            r[j] = r[j] - h[j]
    for j in range(n):
        out[num_imf - 1, j] = r[j]
    return out


# ---------------------------------------------------------------------------
# Ensemble
# ---------------------------------------------------------------------------
@njit(cache=True)
def _sum(v):
    """MATLAB's sum(): sequential up to 44 elements, four interleaved sums above."""
    n = v.shape[0]
    if n <= 44:
        s = 0.0
        for i in range(n):
            s += v[i]
        return s
    a0 = a1 = a2 = a3 = 0.0
    i = 0
    while i + 3 < n:
        a0 += v[i]
        a1 += v[i + 1]
        a2 += v[i + 2]
        a3 += v[i + 3]
        i += 4
    r = n - i
    if r > 0:
        a0 += v[i]
    if r > 1:
        a1 += v[i + 1]
    if r > 2:
        a2 += v[i + 2]
    return ((a0 + a1) + a2) + a3


@njit(cache=True)
def _std(v):
    n = v.shape[0]
    mean = _sum(v) / n
    d = np.empty(n)
    for i in range(n):
        t = v[i] - mean
        d[i] = t * t
    return math.sqrt(_sum(d) / (n - 1))


@njit(cache=True)
def _accumulate(acc, x, z, noise_level, sd, paired, max_sift):
    """Add the modes of x + noise (and of x - noise, if paired) to acc."""
    num_imf, n = acc.shape
    noisy = np.empty(n)
    for k in range(z.shape[0]):
        for sign in ((1.0, -1.0) if paired else (1.0, 0.0)):
            if sign == 0.0:
                continue
            for j in range(n):
                noisy[j] = x[j] + sign * ((z[k, j] * noise_level) * sd)
            modes = _emd(noisy, num_imf, max_sift)
            for q in range(num_imf):
                for j in range(n):
                    acc[q, j] = acc[q, j] + modes[q, j]


def _signal(x):
    a = np.asarray(x)
    if np.iscomplexobj(a):
        raise TypeError("x must be real")
    a = np.asarray(a, dtype=np.float64)
    if a.ndim == 2 and 1 in a.shape:
        a = a.ravel()
    if a.ndim != 1:
        raise ValueError(f"x must be a single signal (1-D), got shape {a.shape}; "
                         "call the function once per channel")
    if a.size < 4:
        raise ValueError(f"x needs at least 4 samples, got {a.size}")
    if not np.isfinite(a).all():
        raise ValueError("x contains NaN or infinite values; remove or interpolate them first")
    return np.ascontiguousarray(a)


def _count(value, name):
    try:
        value = operator.index(value)
    except TypeError:
        raise TypeError(f"{name} must be an integer, got {value!r}") from None
    if value < 1:
        raise ValueError(f"{name} must be at least 1, got {value}")
    return value


def _modes(num_imf, n):
    # floor(log2(n)), without rounding trouble at powers of two
    return n.bit_length() - 1 if num_imf is None else _count(num_imf, "num_imf")


def emd(x, num_imf=None, max_sift=10):
    """Empirical mode decomposition.

    Parameters
    ----------
    x : 1-D array of real numbers, at least 4 samples, no NaN.
    num_imf : number of rows to return, residue included. Default floor(log2(n)).
    max_sift : sifting iterations per mode (always all of them are done).

    Returns
    -------
    Array (num_imf, n). Row 0 is the fastest mode, the last row is the residue.
    The rows add up to x.
    """
    x = _signal(x)
    return _emd(x, _modes(num_imf, x.size), _count(max_sift, "max_sift"))


def _ensemble(x, noise_level, ensemble, num_imf, max_sift, rng, paired):
    x = _signal(x)
    n = x.size
    num_imf = _modes(num_imf, n)
    max_sift = _count(max_sift, "max_sift")
    ensemble = _count(ensemble, "ensemble")
    noise_level = float(noise_level)
    if not (math.isfinite(noise_level) and noise_level >= 0):
        raise ValueError(f"noise_level must be zero or positive, got {noise_level}")
    if noise_level == 0:
        return _emd(x, num_imf, max_sift)
    if rng is None:
        draw = _MatlabNoise().draw
    elif isinstance(rng, np.random.Generator):
        def draw(members, n):
            return rng.standard_normal((members, n))
    else:
        raise TypeError("rng must be a numpy.random.Generator, e.g. numpy.random.default_rng(7)")
    sd = _std(x)
    acc = np.zeros((num_imf, n))
    block = max(1, 2_000_000 // n)                  # keeps memory use small
    for start in range(0, ensemble, block):
        z = draw(min(block, ensemble - start), n)
        _accumulate(acc, x, z, noise_level, sd, paired, max_sift)
    return acc / (2 * ensemble if paired else ensemble)


def eemd(x, noise_level=0.2, ensemble=100, num_imf=None, max_sift=10, rng=None):
    """Ensemble empirical mode decomposition.

    Averages the EMD of many copies of x, each with different white noise added.

    Parameters
    ----------
    x, num_imf, max_sift : as in `emd`.
    noise_level : noise amplitude, as a fraction of the standard deviation of x.
        With 0, plain EMD is returned.
    ensemble : number of noise realisations.
    rng : None gives MATLAB's noise, the same on every call. Pass a
        numpy.random.Generator to use other noise.

    Returns
    -------
    Array (num_imf, n), fastest mode first, residue last. The rows add up to x only
    approximately, because some of the added noise remains.
    """
    return _ensemble(x, noise_level, ensemble, num_imf, max_sift, rng, False)


def ceemd(x, noise_level=0.2, ensemble=100, num_imf=None, max_sift=10, rng=None):
    """Complementary ensemble EMD.

    Like `eemd`, but every noise realisation is used twice, added and subtracted,
    so the noise cancels and the rows add up to x. `ensemble` counts the pairs, as in
    MATLAB: ensemble=100 means 200 decompositions.
    """
    return _ensemble(x, noise_level, ensemble, num_imf, max_sift, rng, True)
