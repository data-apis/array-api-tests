import math

import pytest
from hypothesis import given, strategies as st

from array_api_tests import dtype_helpers as dh
from array_api_tests.test_special_cases import parse_binary_case, parse_result


def test_parse_result():
    check_result, _ = parse_result(
        "an implementation-dependent approximation to ``+3π/4``"
    )
    assert check_result(3 * math.pi / 4)


@pytest.mark.parametrize("sign", ["", "+", "-"])
@given(data=st.data())
def test_shared_operands(sign, data):
    case = parse_binary_case(f"If ``x1_i`` is ``{sign}x2_i``, the result is ``0``")
    dtype = dh.widest_real_dtype
    x1 = data.draw(case.x1_cond_from_dtype(dtype), label="x1")
    x2 = data.draw(case.x2_cond_from_dtype(dtype), label="x2")
    assert case.cond(x1, x2)
