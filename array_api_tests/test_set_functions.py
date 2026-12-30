# TODO: disable if opted out, refactor things
import cmath
import math
from collections import Counter

import pytest
from hypothesis import assume, given
from hypothesis import strategies as st

from . import _array_module as xp
from . import dtype_helpers as dh
from . import hypothesis_helpers as hh
from . import pytest_helpers as ph
from . import shape_helpers as sh

pytestmark = [pytest.mark.data_dependent_shapes, pytest.mark.unvectorized]


def _assert_unique_values(func_name, x, values, *, counts=None, repr_name="out.values"):
    ph.assert_dtype(
        func_name, in_dtype=x.dtype, out_dtype=values.dtype, repr_name=f"{repr_name}.dtype"
    )
    if counts is not None:
        ph.assert_default_index(func_name, counts.dtype, repr_name="out.counts.dtype")
        ph.assert_shape(
            func_name, out_shape=counts.shape, expected=values.shape, repr_name="out.counts.shape"
        )

    scalar_type = dh.get_scalar_type(x.dtype)
    expected_counts = Counter(scalar_type(x[idx]) for idx in sh.ndindex(x.shape))
    seen = {}
    nans = 0
    for idx in sh.ndindex(values.shape):
        val = scalar_type(values[idx])
        if cmath.isnan(val):
            nans += 1
            expected = 1  # Each NaN is distinct.
        else:
            expected = expected_counts[val]
            assert expected > 0, f"{repr_name}[{idx}]={val}, but {val} not in input array"
            assert val not in seen, (
                f"{repr_name}[{idx}]={val}, but {val} is also in {repr_name}[{seen[val]}]"
            )
            seen[val] = idx
        if counts is not None:
            count = int(counts[idx])
            assert count == expected, (
                f"out.counts[{idx}]={count} for {repr_name}[{idx}]={val}, "
                f"but should be {expected}"
            )

    if dh.is_float_dtype(values.dtype):
        assume(math.prod(x.shape) <= 128)  # may not be representable
        expected = sum(n for val, n in expected_counts.items() if cmath.isnan(val))
        assert nans == expected, f"{nans} NaNs in {repr_name}, but should be {expected}"


def _assert_inverse_indices(func_name, x, out):
    ph.assert_default_index(
        func_name, out.inverse_indices.dtype, repr_name="out.inverse_indices.dtype"
    )
    ph.assert_shape(
        func_name,
        out_shape=out.inverse_indices.shape,
        expected=x.shape,
        repr_name="out.inverse_indices.shape",
    )
    for idx in sh.ndindex(out.inverse_indices.shape):
        ridx = int(out.inverse_indices[idx])
        val = out.values[ridx]
        expected = x[idx]
        msg = (
            f"out.inverse_indices[{idx}]={ridx} results in out.values[{ridx}]={val}, "
            f"but should result in x[{idx}]={expected}"
        )
        if dh.is_float_dtype(out.values.dtype) and xp.isnan(expected):
            assert xp.isnan(val), msg
        else:
            assert val == expected, msg


@given(hh.arrays(dtype=hh.all_dtypes, shape=hh.shapes(min_side=1)))
def test_unique_all(x):
    repro_snippet = ph.format_snippet(f"xp.unique_all({x!r})")
    try:
        out = xp.unique_all(x)
        assert hasattr(out, "values")
        assert hasattr(out, "indices")
        assert hasattr(out, "inverse_indices")
        assert out.counts is not None

        _assert_unique_values("unique_all", x, out.values, counts=out.counts)
        ph.assert_default_index(
            "unique_all", out.indices.dtype, repr_name="out.indices.dtype"
        )
        assert (
            out.indices.shape == out.values.shape
        ), f"{out.indices.shape=}, but should be {out.values.shape=}"

        scalar_type = dh.get_scalar_type(out.values.dtype)
        firsts = {}
        for i, idx in enumerate(sh.ndindex(x.shape)):
            firsts.setdefault(scalar_type(x[idx]), i)

        for idx in sh.ndindex(out.indices.shape):
            val = scalar_type(out.values[idx])
            if cmath.isnan(val):
                break
            i = int(out.indices[idx])
            expected = firsts[val]
            assert i == expected, (
                f"out.values[{idx}]={val} and out.indices[{idx}]={i}, "
                f"but first occurrence of {val} is at {expected}"
            )

        _assert_inverse_indices("unique_all", x, out)
    except Exception as exc:
        ph.add_note(exc, repro_snippet)
        raise


@given(hh.arrays(dtype=hh.all_dtypes, shape=hh.shapes(min_side=1)))
def test_unique_counts(x):
    repro_snippet = ph.format_snippet(f"xp.unique_counts({x!r})")
    try:
        out = xp.unique_counts(x)
        assert hasattr(out, "values")
        assert out.counts is not None
        _assert_unique_values("unique_counts", x, out.values, counts=out.counts)
    except Exception as exc:
        ph.add_note(exc, repro_snippet)
        raise


@given(hh.arrays(dtype=hh.all_dtypes, shape=hh.shapes(min_side=1)))
def test_unique_inverse(x):
    repro_snippet = ph.format_snippet(f"xp.unique_inverse({x!r})")
    try:
        out = xp.unique_inverse(x)
        assert hasattr(out, "values")
        assert hasattr(out, "inverse_indices")
        _assert_unique_values("unique_inverse", x, out.values)
        _assert_inverse_indices("unique_inverse", x, out)
    except Exception as exc:
        ph.add_note(exc, repro_snippet)
        raise


@given(hh.arrays(dtype=hh.all_dtypes, shape=hh.shapes(min_side=1)))
def test_unique_values(x):
    repro_snippet = ph.format_snippet(f"xp.unique_values({x!r})")
    try:
        out = xp.unique_values(x)
        _assert_unique_values("unique_values", x, out, repr_name="out")
    except Exception as exc:
        ph.add_note(exc, repro_snippet)
        raise


@pytest.mark.min_version("2025.12")
class TestIsin:
    @given(
        hh.mutually_promotable_dtypes(2, dtypes=dh.all_int_dtypes),
        hh.kwargs(invert=st.booleans()),
        st.data()
    )
    def test_isin(self, dt, kw, data):
        x1 = data.draw(hh.arrays(dtype=dt[0], shape=hh.shapes()))
        x2 = data.draw(hh.arrays(dtype=dt[1], shape=hh.shapes()))

        repro_snippet = ph.format_snippet(f"xp.isin({x1!r}, {x2!r}, **kw) with {kw = }")
        try:
            out = xp.isin(x1, x2, **kw)

            assert out.dtype == xp.bool
            assert out.shape == x1.shape
            # TODO value tests
        except Exception as exc:
            ph.add_note(exc, repro_snippet)
            raise

    @given(
        x1x2=hh.array_and_py_scalar(dh.all_int_dtypes),
        kw=hh.kwargs(invert=st.booleans())
    )
    def test_isin_scalars(self, x1x2, kw):
        x1, x2 = x1x2

        repro_snippet = ph.format_snippet(f"xp.isin({x1!r}, {x2!r}, **kw) with {kw = }")
        try:
            out = xp.isin(x1, x2, **kw)

            assert out.dtype == xp.bool
            assert out.shape == () if isinstance(x1, int) else x1.shape
            # TODO value tests
        except Exception as exc:
            ph.add_note(exc, repro_snippet)
            raise
