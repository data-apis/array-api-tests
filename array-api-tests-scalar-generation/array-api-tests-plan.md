# Consolidating scalar generation in array-api-tests

**Base** — [data-apis/array-api-tests at a25c14f](https://github.com/data-apis/array-api-tests/tree/a25c14f825288e96304ec5ba8c9c135394c776c6)

**Status** — The eight reviewed refactoring steps are packaged as patches 0001–0008. Patch 0009 is a separate fix for an existing bug in equal-operand generation. Plan Step 9 remains open for cross-library validation on the destination machine.

## Apply the series

The archive contains this plan and nine Git mail patches. Each patch has a subject and commit message. Git will use the author recorded in the patches, Codex, and your configured committer identity.

Extract the archive alongside the repository. From the root of a clean checkout at the base revision, apply all nine patches in order.

```sh
series=../array-api-tests-scalar-generation
git status --short
git am "$series"/000[1-9]-*.patch
git log -9 --reverse --oneline
```

For separate review, apply only the refactor with `git am "$series"/000[1-8]-*.patch`. Then apply the fix with `git am "$series"/0009-*.patch`. Use one route only. If you already applied the earlier raw diffs, skip the corresponding mail patches. A stopped application can be inspected with `git am --show-current-patch=diff`.

## Generation rules

Use `hh.from_dtype()` for Python scalar values. Draw the concrete dtype at the call site. Keep the existing square-root defaults, per-component complex bounds and helper signature.

| Desired values | Call |
| --- | --- |
| Reduced default range | `hh.from_dtype(dtype)` |
| Full dtype range | `hh.from_dtype(dtype, **hh.full_range)` |
| Full finite range | `hh.from_dtype(dtype, **hh.full_range, **hh.finite)` |
| Full nonnegative range | `hh.from_dtype(dtype, min_value=0, max_value=None)` |
| Full range with caller overrides | `hh.from_dtype(dtype, **(hh.full_range | kwds))` |
| Full finite array elements | `hh.arrays(dtype, shape, elements=hh.full_range | hh.finite)` |

An omitted bound gets the reduced default. Explicit `None` relaxes that side only. For example, `int8` defaults to −11 through 11. Passing only `min_value=None` expands it to −128 through 11. Passing both bounds as `None` restores −128 through 127. Keep finite constraints independent of the range, and put caller overrides last when merging dictionaries.

## Implementation and review checklist

| Step | Patch | Change and review focus |
| --- | --- | --- |
| 1 | `0001-document-from-dtype-bounds.patch` | Preserve the local docstring through `wraps`. Add meta-tests for omitted, one-sided, explicit, and full bounds, large finite floats and independent complex components. The generator body stays unchanged. |
| 2 | `0002-define-scalar-options.patch` | Define `full_range` and `finite` as composable keyword dictionaries next to `from_dtype`. |
| 3 | `0003-reuse-finite-constraints.patch` | Replace duplicate finite options in shared helpers, creation tests and elementwise tests. Keep matrix and tolerance bounds and avoid modifying the shared dictionaries. |
| 4 | `0004-migrate-searchsorted.patch` | Keep both `x1` draws unique and finite across the full dtype range. Draw and label the scalar `x2` dtype separately. Preserve the integer option for floating arrays. |
| 5 | `0005-migrate-clip.patch` | Draw the two bounds independently. Retain mixed integer/float pairs, non-finite floats, arrays and `None`. |
| 6 | `0006-migrate-array-and-py-scalar.patch` | Select a concrete scalar dtype. Preserve the shift bounds of 1 through 3, the restricted floating array range, signed and unsigned array defaults, and both operand orders. |
| 7 | `0007-migrate-binary-special-cases.patch` | Draw from the full range inside `st.shared`. Keep the sharing key and one-sided condition overrides. Update the parser documentation. |
| 8 | `0008-remove-obsolete-strategies.patch` | Remove `scalars()`, `array_scalars()` and the unused `complex_numbers` import. Keep `full` for integer indices and `bool_dtype` for special-case tests. |

### Additional fix — 0009-fix-equal-operands.patch

The previous mapping could generate the function object `noop` as an operand for an equality condition. The fix selects `operator.neg` or `noop` before applying the mapping to the shared numeric value. A regression test covers references with no sign, an explicit plus and a minus. This change is separate from the refactor so its effect can be evaluated independently.

## 9. Cross-library validation

**Pending on the destination machine.** Add the exact commands, backend versions and API settings below. Compare the same configurations on the base, after 0008 and after 0009. Use the same submodule revision and Hypothesis settings for each comparison.

| Library and version | API version and configuration | Command | Base | After 0008 | After 0009 |
| --- | --- | --- | --- | --- | --- |
| | | | | | |

- [ ] Record the Python, Hypothesis and library versions, submodule revision, dtype exclusions and example count.
- [ ] Run the meta-tests for hypothesis helpers and special cases, then the affected compliance tests and full suite. Separate new failures from skips, expected failures and unexpected passes.
- [ ] Increase the example count on the affected tests. Check integer endpoints, float32 representability, non-finite values, complex components and Hypothesis health checks.
- [ ] Check independent clip bounds, scalar searchsorted inputs, both operand orders, shift bounds, and shared equal and opposite values. Record any backend-specific differences and untested configurations.

## Checks completed before handoff

The nine mail patches were replayed in order on a fresh copy of the upstream source archive. Each intermediate source tree matched the corresponding reviewed diff. The changed Python files compiled. Isolated checks during development covered generation options, selected scalar and array pairs, and the special-case parser. Full backend validation remains pending.
