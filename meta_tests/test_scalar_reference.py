import operator

import pytest

from array_api_tests import _array_module as xp
from array_api_tests.test_operators_and_elementwise_functions import (
    right_scalar_assert_against_refimpl,
)


def test_right_scalar_checks_values():
    left = xp.asarray([5], dtype=xp.int32)
    wrong = xp.asarray([42], dtype=xp.int32)
    with pytest.raises(AssertionError, match="42"):
        right_scalar_assert_against_refimpl("remainder", left, 2, wrong, operator.mod)


def test_right_scalar_boolean_result():
    left = xp.asarray([1, 2], dtype=xp.int32)
    result = xp.asarray([True, False], dtype=xp.bool)
    right_scalar_assert_against_refimpl(
        "less", left, 2, result, operator.lt, res_stype=bool
    )
    with pytest.raises(AssertionError):
        right_scalar_assert_against_refimpl(
            "less", left, 1, result, operator.lt, res_stype=bool
        )


def test_right_scalar_skips_filtered_divisor():
    left = xp.asarray([1.0], dtype=xp.float32)
    right_scalar_assert_against_refimpl("divide", left, 0.0, left, operator.truediv)
