"""Run with:  python -m pytest"""
import numpy as np
import pytest

from eemd import ceemd, eemd, emd
from eemd.verify import checks

T = np.arange(1001) / 100.0
X = np.sin(2 * np.pi * T) + 0.5 * np.sin(2 * np.pi * 0.13 * T) + 0.1 * T


@pytest.mark.parametrize("name, ours, reference", list(checks()), ids=lambda v: v if isinstance(v, str) else "")
def test_reference_results(name, ours, reference):
    assert np.array_equal(ours, reference)


def test_shape_and_reconstruction():
    for modes in (emd(X), ceemd(X, 0.2, 50)):
        assert modes.shape == (9, 1001)                     # floor(log2(1001)) = 9
        assert np.abs(modes.sum(axis=0) - X).max() < 1e-12
    assert np.abs(eemd(X, 0.2, 50).sum(axis=0) - X).max() < 0.2     # only approximate


@pytest.mark.parametrize("n, expected", [(4, 2), (63, 5), (64, 6), (65, 6), (1024, 10)])
def test_default_number_of_modes(n, expected):
    assert emd(X[:1] + np.sin(np.arange(n))).shape == (expected, n)


def test_options():
    assert eemd(X, 0.2, 5, num_imf=4).shape == (4, 1001)
    assert not np.array_equal(emd(X, max_sift=5), emd(X))
    assert np.array_equal(eemd(X, 0, 5), emd(X))
    assert np.array_equal(ceemd(X, 0, 5), emd(X))


def test_repeatable_and_input_untouched():
    x = X.copy()
    assert np.array_equal(eemd(x, 0.2, 20), eemd(x, 0.2, 20))
    assert np.array_equal(x, X)


def test_other_noise():
    a = eemd(X, 0.2, 20, rng=np.random.default_rng(7))
    assert np.array_equal(a, eemd(X, 0.2, 20, rng=np.random.default_rng(7)))
    assert not np.array_equal(a, eemd(X, 0.2, 20))


def test_result_does_not_depend_on_block_size():
    # 250,000 samples x 10 members needs two blocks of noise
    x = np.sin(np.arange(250_000) / 50.0)
    whole = eemd(x, 0.2, 10, num_imf=2, max_sift=1)
    from eemd import _core
    z = _core._MatlabNoise().draw(10, x.size)
    acc = np.zeros((2, x.size))
    _core._accumulate(acc, x, z, 0.2, _core._std(x), False, 1)
    assert np.array_equal(whole, acc / 10)


def test_accepts_lists_integers_rows_and_columns():
    r = emd(X)
    for x in (list(X), X.reshape(1, -1), X.reshape(-1, 1), X[::-1][::-1]):
        assert np.array_equal(emd(x), r)
    assert emd([1, 5, 2, 7, 3, 9, 4, 8]).shape == (3, 8)


@pytest.mark.parametrize("bad, error", [
    (np.where(np.arange(1001) == 500, np.nan, X), ValueError),
    (np.where(np.arange(1001) == 500, np.inf, X), ValueError),
    (X[:1000].reshape(2, 500), ValueError),
    (X[:3], ValueError),
    (3.0, ValueError),
    (X + 1j, TypeError),
])
def test_bad_signals_are_refused(bad, error):
    for f in (emd, eemd, ceemd):
        with pytest.raises(error):
            f(bad)


@pytest.mark.parametrize("kwargs, error", [
    (dict(noise_level=-0.1), ValueError), (dict(noise_level=float("nan")), ValueError),
    (dict(ensemble=0), ValueError), (dict(ensemble=2.5), TypeError),
    (dict(num_imf=0), ValueError), (dict(max_sift=0), ValueError), (dict(rng=7), TypeError),
])
def test_bad_options_are_refused(kwargs, error):
    with pytest.raises(error):
        eemd(X, **kwargs)
