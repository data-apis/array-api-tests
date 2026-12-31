"""
This is a very basic test to see what names are defined in a library. It
does not even require functioning hypothesis array_api support.
"""

import pytest

from . import api_version, xp
from .dtype_helpers import complex_names, dtype_names, skip_dtypes
from .stubs import (array_attributes, array_methods, category_to_funcs,
                    extension_to_funcs, EXTENSIONS, name_to_mod)

has_name_params = []
for ext, stubs in extension_to_funcs.items():
    for stub in stubs:
        has_name_params.append(
            pytest.param(ext, stub.__name__, marks=pytest.mark.xp_extension(ext))
        )
for cat, stubs in category_to_funcs.items():
    for stub in stubs:
        has_name_params.append(pytest.param(cat, stub.__name__))
for meth in array_methods:
    has_name_params.append(pytest.param('array_method', meth.__name__))
for attr in array_attributes:
    has_name_params.append(pytest.param('array_attribute', attr))
for name in name_to_mod["constants"].__all__:
    has_name_params.append(pytest.param("constant", name))
has_name_params.append(pytest.param("attribute", "__array_api_version__"))

# Use the standard names, even when a dtype is absent from the array module.
for name in dtype_names:
    if api_version < "2022.12" and name in complex_names:
        continue
    marks = []
    if name in skip_dtypes:
        marks.append(pytest.mark.skip(reason=f"{name} in ARRAY_API_TESTS_SKIP_DTYPES"))
    has_name_params.append(pytest.param("dtype", name, marks=marks))


@pytest.mark.parametrize("category, name", has_name_params)
def test_has_names(category, name):
    if category in EXTENSIONS:
        ext_mod = getattr(xp, category)
        assert hasattr(ext_mod, name), f"{xp.__name__} is missing the {category} extension function {name}()"
    elif category in ("constant", "dtype", "attribute"):
        assert hasattr(xp, name), f"{xp.__name__} is missing the {category} {name}"
    elif category.startswith('array_'):
        # TODO: This would fail if ones() is missing.
        arr = xp.ones((1, 1))
        if category == 'array_attribute':
            assert hasattr(arr, name), f"The {xp.__name__} array object is missing the attribute {name}"
        else:
            assert hasattr(arr, name), f"The {xp.__name__} array object is missing the method {name}()"
    else:
        assert hasattr(xp, name), f"{xp.__name__} is missing the {category} function {name}()"
