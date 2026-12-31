from types import SimpleNamespace

import pytest
from hypothesis import given

from array_api_tests import dtype_helpers as dh
from array_api_tests import hypothesis_helpers as hh
from array_api_tests import test_has_names
from array_api_tests import _array_module as xp
from array_api_tests ._array_module import _UndefinedStub


# e.g. PyTorch only supports uint8 currently
@pytest.mark.skipif(isinstance(xp.uint8, _UndefinedStub), reason="uint8 not defined")
@pytest.mark.skipif(
    not all(isinstance(d, _UndefinedStub) for d in dh.uint_dtypes[1:]),
    reason="uints defined",
)
@given(hh.mutually_promotable_dtypes(dtypes=dh.uint_dtypes))
def test_mutually_promotable_dtypes(pair):
    assert pair == (xp.uint8, xp.uint8)


@pytest.mark.parametrize("name", ["newaxis", "uint16", "__array_api_version__"])
def test_missing_namespace_name(monkeypatch, name):
    monkeypatch.setattr(test_has_names, "xp", SimpleNamespace(__name__="partial"))
    cases = [p.values for p in test_has_names.has_name_params if p.values[1] == name]
    assert len(cases) == 1
    with pytest.raises(AssertionError, match=name):
        test_has_names.test_has_names(*cases[0])
