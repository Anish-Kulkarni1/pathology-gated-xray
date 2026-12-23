"""zip_strict keeps zip(strict=True) semantics on every supported Python, including 3.9."""

import pytest

from src.utils.compat import _zip_strict_py39, zip_strict


@pytest.mark.parametrize("fn", [zip_strict, _zip_strict_py39])
def test_equal_lengths_zip_normally(fn):
    assert list(fn([1, 2, 3], "abc")) == [(1, "a"), (2, "b"), (3, "c")]
    assert list(fn([], [])) == []


@pytest.mark.parametrize("fn", [zip_strict, _zip_strict_py39])
@pytest.mark.parametrize("a,b", [([1, 2, 3], "ab"), ([1], "abc"), ([], "a")])
def test_unequal_lengths_raise(fn, a, b):
    with pytest.raises(ValueError):
        list(fn(a, b))


def test_works_on_generators_and_pandas():
    import pandas as pd

    s = pd.Series(["x", "y"])
    assert dict(zip_strict(s.astype(str), (str(i) for i in range(2)))) == {"x": "0", "y": "1"}
    with pytest.raises(ValueError):
        dict(_zip_strict_py39(s, pd.Series(["only one"])))
