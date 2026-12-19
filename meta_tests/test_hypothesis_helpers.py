from math import isfinite, prod, sqrt
from typing import Type

import pytest
from hypothesis import find, given, settings
from hypothesis import strategies as st
from hypothesis.errors import Unsatisfiable

from array_api_tests import _array_module as xp
from array_api_tests import array_helpers as ah
from array_api_tests import dtype_helpers as dh
from array_api_tests import hypothesis_helpers as hh
from array_api_tests import xps
from array_api_tests ._array_module import _UndefinedStub

UNDEFINED_DTYPES = any(isinstance(d, _UndefinedStub) for d in dh.all_dtypes)
pytestmark = [pytest.mark.skipif(UNDEFINED_DTYPES, reason="undefined dtypes")]


@pytest.mark.skipif(xp.int8 not in dh.int_dtypes, reason="int8 unavailable")
@pytest.mark.parametrize(
    "bounds, lo, hi",
    [
        ({}, -11, 11),
        ({"min_value": None}, -128, 11),
        ({"max_value": None}, -11, 127),
        ({"min_value": None, "max_value": None}, -128, 127),
        ({"min_value": 20, "max_value": 30}, 20, 30),
    ],
)
def test_from_dtype_bounds(bounds, lo, hi):
    values = hh.from_dtype(xp.int8, **bounds)

    @given(values)
    def check(value):
        assert lo <= value <= hi

    check()
    # A narrower strategy would also pass the containment check.
    find(values, lambda x: x == lo)
    find(values, lambda x: x == hi)


@pytest.mark.parametrize("dtype", dh.real_float_dtypes)
def test_from_dtype_full_finite_range(dtype):
    values = hh.from_dtype(
        dtype, min_value=None, max_value=None, allow_nan=False, allow_infinity=False
    )

    @given(values)
    def check(value):
        assert isfinite(value)

    check()
    threshold = 2 * sqrt(dh.dtype_ranges[dtype].max)
    find(values, lambda x: isfinite(x) and abs(x) > threshold)


@pytest.mark.parametrize("dtype", dh.complex_dtypes)
@given(data=st.data())
def test_from_dtype_complex_bounds(dtype, data):
    value = data.draw(hh.from_dtype(dtype, min_value=2, max_value=2.5), label="value")
    assert 2 <= value.real <= 2.5
    assert 2 <= value.imag <= 2.5


@pytest.mark.parametrize("dtype", [xp.bool, st.just(xp.bool)], ids=["dtype", "strategy"])
@given(data=st.data())
def test_arrays_no_scalars(dtype, data):
    x = data.draw(hh.arrays_no_scalars(dtype, ()))
    assert type(x) is type(xp.asarray(False))


def test_arrays_zero_dimensional():
    array = xp.asarray(False)
    values = hh.arrays(hh.all_dtypes, ())
    find(values, lambda x: type(x) is type(array))
    if type(array[()]) is not type(array):
        find(values, lambda x: type(x) is type(array[()]))


@given(hh.mutually_promotable_dtypes(dtypes=dh.real_float_dtypes))
def test_mutually_promotable_dtypes(pair):
    assert pair in (
        (xp.float32, xp.float32),
        (xp.float32, xp.float64),
        (xp.float64, xp.float32),
        (xp.float64, xp.float64),
    )


@given(
    hh.mutually_promotable_dtypes(
        dtypes=[xp.uint8, _UndefinedStub("uint16"), xp.uint32]
    )
)
def test_partial_mutually_promotable_dtypes(pair):
    assert pair in (
        (xp.uint8, xp.uint8),
        (xp.uint8, xp.uint32),
        (xp.uint32, xp.uint8),
        (xp.uint32, xp.uint32),
    )


def valid_shape(shape) -> bool:
    return (
        all(isinstance(side, int) for side in shape)
        and all(side >= 0 for side in shape)
        and prod(shape) < hh.MAX_ARRAY_SIZE
    )


@pytest.mark.parametrize("ndim", [1, 2, 5])
def test_single_axis(ndim):
    axes = hh.single_axis(ndim)

    @given(axes)
    def check(axis):
        assert -ndim <= axis < ndim

    check()
    find(axes, lambda axis: axis == -ndim)
    find(axes, lambda axis: axis == ndim - 1)


@given(hh.axes(0))
def test_zero_dimensional_axes(axis):
    assert hh.single_axis(0).is_empty
    assert axis is None


def test_reduction_args():
    args = hh.reduction_args(3, axis=st.just((-1, 0)), ord=st.just(2))
    assert find(args, lambda r: not r[0]) == ({}, (0, 1, 2), False)

    kw = {"axis": (-1, 0), "keepdims": True, "ord": 2}
    assert find(args, lambda r: r[0] == kw) == (kw, (2, 0), True)

    kw = {"axis": (), "keepdims": False}
    assert find(hh.reduction_args(3), lambda r: r[0] == kw) == (kw, (), False)


@given(hh.shapes())
def test_shapes(shape):
    assert valid_shape(shape)


@given(hh.two_mutually_broadcastable_shapes)
def test_two_mutually_broadcastable_shapes(pair):
    for shape in pair:
        assert valid_shape(shape)


@given(data=st.data())
def test_array_pairs(data):
    dtypes = [(xp.bool, dh.default_int), (dh.default_int, dh.default_float)]
    shapes = [((), (1,)), ((2,), (3,))]
    left, right = hh.array_pairs(st.sampled_from(dtypes), st.sampled_from(shapes))

    x2 = data.draw(right)
    x1 = data.draw(left)
    assert (x1.dtype, x2.dtype) in dtypes
    assert (x1.shape, x2.shape) in shapes


@given(*hh.two_mutual_arrays())
def test_two_mutual_arrays(x1, x2):
    assert (x1.dtype, x2.dtype) in dh.promotion_table.keys()


@pytest.mark.parametrize("dtype", dh.uint_dtypes + dh.all_float_dtypes)
@given(data=st.data())
def test_array_and_py_scalar_bounds(dtype, data):
    x, scalar = data.draw(hh.array_and_py_scalar([dtype], min_value=2, max_value=2), label="pair")
    if dh.is_scalar(x):
        x, scalar = scalar, x
    expected = 2 + 2j if dtype in dh.complex_dtypes else 2
    assert scalar == expected
    assert xp.all(x == expected)


def test_two_mutual_arrays_raises_on_bad_dtypes():
    with pytest.raises(TypeError):
        hh.two_mutual_arrays(dtypes=xps.scalar_dtypes())


def test_kwargs():
    results = []

    @given(hh.kwargs(n=st.integers(0, 10), c=st.from_regex("[a-f]")))
    @settings(max_examples=100)
    def run(kw):
        results.append(kw)
    run()

    assert all(isinstance(kw, dict) for kw in results)
    for size in [0, 1, 2]:
        assert any(len(kw) == size for kw in results)

    n_results = [kw for kw in results if "n" in kw]
    assert len(n_results) > 0
    assert all(isinstance(kw["n"], int) for kw in n_results)

    c_results = [kw for kw in results if "c" in kw]
    assert len(c_results) > 0
    assert all(isinstance(kw["c"], str) for kw in c_results)


def test_specified_kwargs():
    results = []

    @given(n=st.integers(0, 10), d=st.none() | xps.scalar_dtypes(), data=st.data())
    @settings(max_examples=100)
    def run(n, d, data):
        kw = data.draw(
            hh.specified_kwargs(
                hh.KVD("n", n, 0),
                hh.KVD("d", d, None),
            ),
            label="kw",
        )
        results.append(kw)
    run()

    assert all(isinstance(kw, dict) for kw in results)

    assert any(len(kw) == 0 for kw in results)

    assert any("n" not in kw.keys() for kw in results)
    assert any("n" in kw.keys() and kw["n"] == 0 for kw in results)
    assert any("n" in kw.keys() and kw["n"] != 0 for kw in results)

    assert any("d" not in kw.keys() for kw in results)
    assert any("d" in kw.keys() and kw["d"] is None for kw in results)
    assert any("d" in kw.keys() and kw["d"] is xp.float64 for kw in results)


def test_specified_args_and_kwargs():
    calls = hh.specified_args_and_kwargs(
        hh.KVD("lower", None, None), hh.KVD("upper", 3, None)
    )
    for expected in [
        ((), {"upper": 3}),
        ((), {"lower": None, "upper": 3}),
        ((None,), {"upper": 3}),
        ((None, 3), {}),
    ]:
        find(calls, lambda call: call == expected)

    @given(calls)
    def check(call):
        args, kwargs = call

        def bounds(lower=None, upper=None):
            return lower, upper

        assert bounds(*args, **kwargs) == (None, 3)

    check()


@given(finite=st.booleans(), dtype=xps.floating_dtypes(), data=st.data())
def test_symmetric_matrices(finite, dtype, data):
    m = data.draw(hh.symmetric_matrices(st.just(dtype), finite=finite), label="m")
    assert m.dtype == dtype
    # TODO: This part of this test should be part of the .mT test
    ah.assert_exactly_equal(m, m.mT)

    if finite:
        ah.assert_finite(m)


@given(dtype=xps.floating_dtypes(), data=st.data())
def test_positive_definite_matrices(dtype, data):
    m = data.draw(hh.positive_definite_matrices(st.just(dtype)), label="m")
    assert m.dtype == dtype
    # TODO: Test that it actually is positive definite


def make_raising_func(cls: Type[Exception], msg: str):
    def raises():
        raise cls(msg)

    return raises

@pytest.mark.parametrize(
    "func",
    [
        make_raising_func(OverflowError, "foo"),
        make_raising_func(RuntimeError, "Overflow when unpacking long"),
        make_raising_func(Exception, "Got an overflow"),
    ]
)
def test_reject_overflow(func):
    @given(data=st.data())
    def test_case(data):
        with hh.reject_overflow():
            func()

    with pytest.raises(Unsatisfiable):
        test_case()
