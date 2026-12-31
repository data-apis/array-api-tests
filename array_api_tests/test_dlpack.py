from enum import Enum

from hypothesis import given, strategies as st
from . import _array_module as xp
from . import pytest_helpers as ph
from . import hypothesis_helpers as hh

# dlpack Enum values,
# https://data-apis.org/array-api/latest/API_specification/generated/array_api.array.__dlpack_device__.html

class DLPackDeviceEnum(Enum):
    CPU = 1
    CUDA = 2
    CPU_PINNED = 3
    OPENCL = 4
    VULKAN = 7
    METAL = 8
    VPI = 9
    ROCM = 10
    CUDA_MANAGED = 13
    ONE_API = 14


@given(dtype=hh.all_dtypes)
def test_dlpack_device(dtype):
    """Test the array object __dlpack_device__ method."""
    # TODO: 1. generate inputs on non-default devices
    x = xp.empty(3, dtype=dtype)
    device_type, device_id = x.__dlpack_device__()

    assert DLPackDeviceEnum(int(device_type))
    assert isinstance(device_id, int)


@given(
    x=hh.arrays(dtype=hh.all_dtypes, shape=hh.shapes(min_dims=1, max_side=2)),
    kw=hh.kwargs(
        copy=st.booleans() | st.none(),
        max_version=st.tuples(st.integers(0, 2), st.just(0)),
        dl_device=st.just((DLPackDeviceEnum.CPU.value, 0)),
    ),
)
def test_dunder_dlpack(x, kw):
    repro_snippet = ph.format_snippet(f"x.__dlpack__(**kw) with {kw = }")

    try:
        x.__dlpack__(**kw)
        # apparently, we cannot do anything with the DLPack capsule from python
    except BufferError as exc:
        dl_device = kw.get("dl_device")
        cross_device = dl_device is not None and dl_device != x.__dlpack_device__()
        if kw.get("copy") is False and cross_device:
            # a no-copy cross-device transfer must be refused with a BufferError
            return

        ph.add_note(exc, repro_snippet)
        raise
    except Exception as exc:
        ph.add_note(exc, repro_snippet)
        raise


@given(dtype_device_pair=hh.device_dtype_pairs, data=st.data())
def test_from_dlpack(dtype_device_pair, data):
    # TODO: 1. test copy;  2. generate inputs on non-default devices;
    #       3. test for copy=False cross-device transfers
    #       4. test 0D arrays / numpy scalars (the latter do not support dlpack ATM)
    dtype, device = dtype_device_pair
    x = data.draw(hh.arrays(dtype=dtype, shape=hh.shapes(min_dims=1, max_side=2)))
    kw = data.draw(hh.kwargs(copy=st.booleans()), label="copy")
    if data.draw(st.booleans(), label="pass device"):
        # Avoid cross-device transfers when copying is forbidden.
        kw["device"] = x.device if kw.get("copy") is False else device

    repro_snippet = ph.format_snippet(
        f"y = xp.from_dlpack({x!r}, **kw) with {kw = }"
    )
    try:
        y = xp.from_dlpack(x, **kw)

        if kw.get("device") is None:
            assert y.device == x.device
            assert xp.all(y == x)
        else:
            assert y.device == kw["device"]

    except Exception as exc:
        ph.add_note(exc, repro_snippet)
        raise
