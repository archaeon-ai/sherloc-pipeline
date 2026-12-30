"""The optional weights apply only to the arithmetic mean."""

import numpy as np
import pytest

from sherloc_pipeline.web.routes.spectra import _compute_average


@pytest.mark.parametrize("n", [1, 2, 3, 12, 49, 100])
@pytest.mark.parametrize("method", ["mean", "median", "trim_mean"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_unweighted_values_and_precision_are_unchanged(fake_config, n, method, dtype):
    data = np.random.default_rng(n).normal(size=(n, 33)).astype(dtype)
    before = data.tobytes()
    values, _, cut, used = _compute_average(data, method, None, fake_config)
    if method == "median":
        expected = np.median(data, axis=0)
    elif method == "trim_mean" and n >= 3:
        k = 2 if n == 100 else 1
        expected = np.sort(data, axis=0)[k:-k].mean(axis=0)
        assert cut == k
    else:
        expected = data.mean(axis=0)
    assert used == method and values.dtype == expected.dtype
    assert values.tobytes() == expected.tobytes()
    assert data.tobytes() == before


def test_weights_apply_once_to_each_channel(fake_config):
    points = np.array([[1.0, 3.0], [2.0, 4.0], [3.0, 2.0]])
    mean, effective, cut, method = _compute_average(
        points, "mean", None, fake_config, weights=[300, 500, 900]
    )
    np.testing.assert_allclose(mean, [4000 / 1700, 4700 / 1700])
    assert (effective, cut, method) == (0.0, 0, "mean")


@pytest.mark.parametrize("weights", [[1, 0], [1, -1], [1, np.inf], [1, np.nan], [1], [[1], [2]]])
def test_invalid_weights_are_rejected(fake_config, weights):
    with pytest.raises(ValueError, match="one finite positive"):
        _compute_average(np.ones((2, 10)), "mean", None, fake_config, weights=weights)


@pytest.mark.parametrize("method", ["trim_mean", "median"])
def test_no_weighted_order_statistic(fake_config, method):
    with pytest.raises(ValueError, match="Only the mean"):
        _compute_average(np.ones((2, 10)), method, None, fake_config, weights=[1, 2])
