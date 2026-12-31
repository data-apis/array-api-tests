from inspect import Parameter, Signature, signature

import pytest

from array_api_tests import test_signatures as signatures
from array_api_tests.test_signatures import _test_inspectable_func


def stub(foo, /, bar=None, *, baz=None):
    pass


stub_sig = signature(stub)


@pytest.mark.parametrize(
    "sig",
    [
        Signature(
            [
                Parameter("foo", Parameter.POSITIONAL_ONLY),
                Parameter("bar", Parameter.POSITIONAL_OR_KEYWORD, default=None),
                Parameter("baz", Parameter.KEYWORD_ONLY, default=None),
            ]
        ),
        Signature(
            [
                Parameter("foo", Parameter.POSITIONAL_ONLY),
                Parameter("bar", Parameter.POSITIONAL_OR_KEYWORD, default=None),
                Parameter("baz", Parameter.POSITIONAL_OR_KEYWORD, default=None),
            ]
        ),
        Signature(
            [
                Parameter("foo", Parameter.POSITIONAL_ONLY),
                Parameter("bar", Parameter.POSITIONAL_OR_KEYWORD, default=None),
                Parameter("qux", Parameter.KEYWORD_ONLY, default=None),
                Parameter("baz", Parameter.KEYWORD_ONLY, default=None),
            ]
        ),
    ],
)
def test_good_sig_passes(sig):
    _test_inspectable_func(sig, stub_sig)


@pytest.mark.parametrize(
    "sig",
    [
        Signature(
            [
                Parameter("foo", Parameter.POSITIONAL_ONLY),
                Parameter("bar", Parameter.POSITIONAL_ONLY, default=None),
                Parameter("baz", Parameter.KEYWORD_ONLY, default=None),
            ]
        ),
        Signature(
            [
                Parameter("foo", Parameter.POSITIONAL_ONLY),
                Parameter("bar", Parameter.KEYWORD_ONLY, default=None),
                Parameter("baz", Parameter.KEYWORD_ONLY, default=None),
            ]
        ),
    ],
)
def test_raises_on_bad_sig(sig):
    with pytest.raises(AssertionError):
        _test_inspectable_func(sig, stub_sig)


@pytest.mark.parametrize(
    "func, reference",
    [
        (lambda x, y: None, lambda x, y=None: None),
        (lambda x, *, y: None, lambda x, *, y=None: None),
        (lambda x, y: None, lambda x: None),
        (lambda x, *, y: None, lambda x: None),
    ],
    ids=["positional", "keyword", "extra-positional", "extra-keyword"],
)
def test_rejects_additional_required_arguments(func, reference):
    with pytest.raises(AssertionError, match="rejects a valid call"):
        _test_inspectable_func(signature(func), signature(reference))


def test_allows_optional_extensions():
    def func(x, bar=0, *args, baz=None, **kwargs):
        pass

    _test_inspectable_func(signature(func), stub_sig)


@pytest.mark.parametrize("generic", [True, False], ids=["generic", "unavailable"])
def test_uninspectable_defaults(monkeypatch, generic):
    def reference(x, /, y=None, *, z=None):
        pass

    calls = []

    def opaque(*args, **kwargs):
        calls.append((args, kwargs))

    if not generic:
        def get_signature(func):
            if func is opaque:
                raise ValueError("no signature available")
            return signature(func)

        monkeypatch.setattr(signatures, "signature", get_signature)

    monkeypatch.setitem(signatures.func_to_specified_args, "reference", {"x": 1})
    signatures._test_func_signature(opaque, reference)
    assert ((1,), {}) in calls
    assert ((1, None), {"z": None}) in calls
    assert ((1,), {"y": None, "z": None}) in calls


def test_uninspectable_requires_optional_argument(monkeypatch):
    def reference(x, /, *, y=None):
        pass

    def opaque(*args, **kwargs):
        if "y" not in kwargs:
            raise TypeError("missing y")

    monkeypatch.setitem(signatures.func_to_specified_args, "reference", {"x": 1})
    with pytest.raises(TypeError, match="missing y"):
        signatures._test_func_signature(opaque, reference)


def test_forwarded_keyword(monkeypatch):
    def reference(x, /, *, axis=None):
        pass

    calls = []

    def wrapper(x, /, **options):
        calls.append((x, options))

    monkeypatch.setitem(signatures.func_to_specified_args, "reference", {"x": 1})
    signatures._test_func_signature(wrapper, reference)
    assert (1, {}) in calls
    assert (1, {"axis": None}) in calls


def test_rejected_keyword():
    def reference(*, axis=None):
        pass

    def wrapper(*, extra=None, **kwargs):
        if "axis" in kwargs:
            raise TypeError("unsupported axis")

    with pytest.raises(TypeError, match="unsupported axis"):
        signatures._test_func_signature(wrapper, reference)


@pytest.mark.parametrize(
    "func, message",
    [
        (lambda: None, "missing from signature"),
        (lambda *, extra, **kw: None, "rejects a valid call"),
        (lambda other=None, /, **kw: None, "pos-only argument"),
    ],
)
def test_check_visible_parameters_before_calling(func, message):
    def reference(*, axis=None, other=None):
        pass

    with pytest.raises(AssertionError, match=message):
        signatures._test_func_signature(func, reference)


def test_keyword_after_varargs():
    def reference(*items, mode="default"):
        pass

    calls = []

    def wrapper(*args, **kwargs):
        calls.append((args, kwargs))

    try:
        signatures._test_func_signature(wrapper, reference)
    except pytest.skip.Exception as exc:
        pytest.fail(f"Expected a call with the keyword: {exc}")
    assert ((), {}) in calls
    assert ((), {"mode": "default"}) in calls


def test_varargs_alone_still_need_samples():
    def reference(*items):
        pass

    def wrapper(*args, **kwargs):
        pytest.fail("No sample inputs available")

    with pytest.raises(pytest.skip.Exception, match="items"):
        signatures._test_func_signature(wrapper, reference)
