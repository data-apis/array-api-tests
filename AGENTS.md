# AGENTS

## General guidelines

- The source of truth for the Array API test suite is the
  [Array API spec](https://data-apis.org/array-api/latest/API_specification/index.html).
- We only test behaviors mandated by the spec. Anything marked as "unspecified",
  "implementation defined", or marked as "MAY" or "SHOULD" is not testable here.
- We target the last published revision of the spec.
- When adding coverage for functionality added or changed in a particular spec
  revision after `2024.12`, use the `@pytest.mark.min_version` decorator.
- Use `hypothesis` strategies and follow the style of existing tests.

## Testing

- To test a function `test_foo` from `test_bar.py` module against `array-api-strict`,
  use 

```
$ ARRAY_API_TESTS_MODULE=array_api_strict pytest array_api_tests/test_bar.py::test_foo --max-examples 1000
```

- Always test against at least `numpy`, `pytorch`, `jax.numpy` and `cupy`, using at least `10000`
  examples. "torch has not been installed" is not an excuse to skip testing it.
- Use wrappers from `array-api-compat` for numpy, torch and cupy. Specifically, use

```
# numpy
$ ARRAY_API_TESTS_MODULE=array_api_compat.numpy pytest array_api_tests/test_bar.py::test_foo --max-examples 10_000

# cupy
ARRAY_API_TESTS_MODULE=array_api_compat.cupy pytest array_api_tests/test_bar.py::test_foo --max-examples 10_000

# pytorch: skip unsigned dtypes
$ ARRAY_API_TESTS_SKIP_DTYPES=uint16,uint32,uint64 ARRAY_API_TESTS_MODULE=array_api_compat.torch pytest array_api_tests/test_bar.py::test_foo --max-examples 10_000

# jax: enable X64 mode
$ JAX_ENABLE_X64 ARRAY_API_TESTS_MODULE=jax.numpy pytest array_api_tests/test_bar.py::test_foo --max-examples 10_000
```

- If `test_foo` from `test_bar.py` fails on a particular backend, first check the relevant
  `*-skips.txt` / `*-xfails.txt` files in `array-api-compat` repository root.
  If your changes allow removing the skip/xfail, state it in the PR description (include
  a brief explanation).
  If your changes create a new failure on a particular backend, investigate: the problem
  might be in the test code, the array-api-compat wrapper or the backend itself:

    - double-check that your changes are correct and only rely on the spec-mandated behavior;
    - isolate a minimal failure reproducer;
    - check the `-compat` wrapper, and compare the test using the wrapped and bare namespaces;
    - check the upstream issue tracker for relevant issues. If found, verify, and add a link
      to the PR description.

- If your change fails on many backends, it is not worth submitting a PR for.


## Repository interaction

- We do not allow unsupervised AI to submit pull requests. Ask your human to review and submit it.
- Make your patch minimal and focused. Do not include unnecessary clean-ups or refactors.
- If you see an opportunity for a clean-up, you may add a note to the PR description.
- Make the PR description short, clear and readable. Ask your human to review it.
- For bug fixes or new failures, include a minimal reproducer in your PR description.
- Do not submit multiple rapid-fire PRs, and your open PR count must not exceed three.
