# Landau invariants

`distortkit invariants analysis.json` answers: *which free-energy terms does the symmetry allow among these modes?* It lists
the polynomial invariants of the parent's space group in the order-parameter components, the allowed terms of a Landau
expansion, and the couplings between modes. It is the counterpart of ISOTROPY's INVARIANTS, but for the modes found in
**your** child.

```bash
distortkit invariants analysis.json                       # every mode above 0.02 A, up to degree 3
distortkit invariants analysis.json --modes X5+,X2-,GM4- --degree 4
distortkit invariants analysis.json --all --json          # every term and coupling, for scripts
```

## How it works

Each mode's order-parameter space is the real irrep space it lives in: the orbit of its displacement field under the parent
group, on the smallest supercell that holds every symmetry image of the child. All arms of the star are therefore present
and the translations act as phases, so **momentum conservation comes out by itself**.

Invariants split by *multidegree*: how many components of each mode a term contains. That split does not depend on the choice
of basis, so results are reported that way.

## Reading the output

### 1. Allowed terms

For each multidegree, the number of independent invariants and how many are *new* (not products of lower-degree ones):

```text
degree 2: X5+^2                         1 invariant(s), 1 new
degree 3: X5+ X2- GM4-                  1 invariant(s), 1 new
degree 3: X5+^3                         1 invariant(s), 1 new
```

For the R-point tilt of the perovskite this gives 1, 2 (one new) and 3 (one new) invariants at degrees 2, 4 and 6: the
generators of degrees 2, 4 and 6 of the cubic group acting on a three-vector. The counts are checked against the Molien
average of the group in the tests.

### 2. Couplings linear in a mode

For each mode s, the **force** that every allowed term linear in s exerts on it when the other modes sit at their measured
amplitudes, and how much of the *measured direction* of s lies in the span of those forces:

```text
GM4- <- X5+ X2-   (degree 3, 1 invariant(s)): induces exactly the measured direction (100% match)
X5+  <- X2- GM4-  (degree 3, 1 invariant(s)): pushes it only 59% along the measured direction (not fully induced ...)
```

- **100 % match**: the coupling induces exactly the direction found in the child.
- **The force vanishes**: the term is allowed but does nothing at these amplitudes.
- **A low match**: other terms of the mode, not these couplings, set its direction. A *primary* mode shows this.

In the fluorite → Pca2₁ example this is the *improper coupling*. The trilinear term X5⁺·X2⁻·GM4⁻ exists, together with
`X5+ X5- X3-`, `X5+ GM4- X5-` and `X5+^3`, but there is no `X2-^3` and no `X5+^2 X2-`. Every secondary mode (X2⁻, GM4⁻, X5⁻,
X3⁻) is induced by the others in exactly the measured direction, while X5⁺ is not. This agrees with the cascade in
[Which mode drives which](explain.md).

:::{important}
- A trilinear term is symmetric in its modes: it says each of the three is permitted by the other two, **not which one drives**.
- Coefficients of the free energy are free. Nothing here says how large a term is, whether the transition is first or
  second order, or which mode goes soft.
- Strain, gradient terms and external fields are not included.
:::

## Options

| Option | Default | Meaning |
|---|---|---|
| `--modes` | every mode above `--min-amp` | the modes to include (labels or ids, comma separated) |
| `--degree` | 3 | highest polynomial degree; 3 gives quadratic, cubic and trilinear terms, 4 adds quartic |
| `--min-amp` | 0.02 Å | ignore modes below this amplitude |
| `--all` | off | list every term and every coupling, not just the new or lowest-order ones |
| `--json` | off | the result as JSON |

## From Python

```python
from distortkit.freeze import Freezer
from distortkit import invariants

fz = Freezer.load("fluorite_to_Pca21_analysis.json")
inv = invariants.compute(fz, ["X5+", "X2-", "GM4-"])
print([inv.term_name(t.degrees) for t in inv.terms if sum(t.degrees) == 3 and t.n_new])
# ['X5+ X2- GM4-', 'X5+^3']
```

See {py:func}`distortkit.invariants.compute` and {py:class}`distortkit.invariants.Invariants`.
