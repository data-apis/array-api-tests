import pytest
from hypothesis import given
from hypothesis import strategies as st

from . import _array_module as xp
from . import dtype_helpers as dh
from . import hypothesis_helpers as hh
from . import pytest_helpers as ph
from . import shape_helpers as sh


@pytest.mark.unvectorized
@given(
    x=hh.arrays(dtype=hh.all_dtypes, shape=hh.shapes(min_side=1)),
    data=st.data(),
)
def test_all(x, data):
    kw, _axes, keepdims = data.draw(hh.reduction_args(x.ndim), label="reduction")

    repro_snippet = ph.format_snippet(f"xp.all({x!r}, **kw) with {kw = }")
    try:
        out = xp.all(x, **kw)

        ph.assert_dtype("all", in_dtype=x.dtype, out_dtype=out.dtype, expected=xp.bool)
        ph.assert_keepdimable_shape(
            "all", in_shape=x.shape, out_shape=out.shape, axes=_axes, keepdims=keepdims, kw=kw
        )
        scalar_type = dh.get_scalar_type(x.dtype)
        for indices, out_idx in zip(sh.axes_ndindex(x.shape, _axes), sh.ndindex(out.shape)):
            result = bool(out[out_idx])
            elements = []
            for idx in indices:
                s = scalar_type(x[idx])
                elements.append(s)
            expected = all(elements)
            ph.assert_scalar_equals("all", type_=scalar_type, idx=out_idx,
                                    out=result, expected=expected, kw=kw)
    except Exception as exc:
        ph.add_note(exc, repro_snippet)
        raise


@pytest.mark.unvectorized
@given(
    x=hh.arrays(dtype=hh.all_dtypes, shape=hh.shapes()),
    data=st.data(),
)
def test_any(x, data):
    kw, _axes, keepdims = data.draw(hh.reduction_args(x.ndim), label="reduction")

    repro_snippet = ph.format_snippet(f"xp.any({x!r}, **kw) with {kw = }")
    try:
        out = xp.any(x, **kw)

        ph.assert_dtype("any", in_dtype=x.dtype, out_dtype=out.dtype, expected=xp.bool)
        ph.assert_keepdimable_shape(
            "any", in_shape=x.shape, out_shape=out.shape, axes=_axes, keepdims=keepdims, kw=kw,
        )
        scalar_type = dh.get_scalar_type(x.dtype)
        for indices, out_idx in zip(sh.axes_ndindex(x.shape, _axes), sh.ndindex(out.shape)):
            result = bool(out[out_idx])
            elements = []
            for idx in indices:
                s = scalar_type(x[idx])
                elements.append(s)
            expected = any(elements)
            ph.assert_scalar_equals("any", type_=scalar_type, idx=out_idx,
                                    out=result, expected=expected, kw=kw)
    except Exception as exc:
        ph.add_note(exc, repro_snippet)
        raise


@st.composite
def diff_inputs(draw):
    x = draw(hh.arrays(hh.numeric_dtypes, hh.shapes(min_dims=1, min_side=1)))
    axis = draw(hh.single_axis(x.ndim) | st.just(-1))
    n = draw(st.integers(1, min(x.shape[axis], 3)))
    return x, axis, n


@pytest.mark.unvectorized
@pytest.mark.min_version("2024.12")
@given(diff_inputs())
def test_diff(inputs):
    x, axis, n = inputs
    repro_snippet = ph.format_snippet(f"xp.diff({x!r}, axis={axis}, n={n})")
    try:
        out = xp.diff(x, axis=axis, n=n)

        expected_shape = list(x.shape)
        expected_shape[axis] -= n

        assert out.shape == tuple(expected_shape)

        # value test
        if n == 1:
            for idx in sh.ndindex(out.shape):
                l = list(idx)
                l[axis] += 1
                assert out[idx] == x[tuple(l)] - x[idx], f"diff failed with {idx = }"
    except Exception as exc:
        ph.add_note(exc, repro_snippet)
        raise


@pytest.mark.min_version("2024.12")
@pytest.mark.unvectorized
@given(diff_inputs(), st.data())
def test_diff_append_prepend(inputs, data):
    x, axis, n = inputs

    def draw_extension(name):
        shape = list(x.shape)
        shape[axis] = data.draw(st.integers(1, 2 * shape[axis]), label=f"{name}_axis")
        return data.draw(hh.arrays(dtype=x.dtype, shape=tuple(shape)), label=name)

    append = draw_extension("append")
    prepend = draw_extension("prepend")
    repro_snippet = ph.format_snippet(
        f"xp.diff({x!r}, axis={axis}, n={n}, append={append!r}, prepend={prepend!r})"
    )
    try:
        out = xp.diff(x, axis=axis, n=n, append=append, prepend=prepend)

        in_1 = xp.concat((prepend, x, append), axis=axis)
        out_1 = xp.diff(in_1, axis=axis, n=n)

        assert out.shape == out_1.shape
        for idx in sh.ndindex(out.shape):
            assert out[idx] == out_1[idx], f"{idx = }"
    except Exception as exc:
        ph.add_note(exc, repro_snippet)
        raise

