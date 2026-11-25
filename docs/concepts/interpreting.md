# Interpreting results

A guide to every block of the reports, and to what each number does and does not tell you. Examples are from the hafnia pair
Pbcm → Pca2₁ (`distortkit compare examples/hfo2/Pbcm.cif examples/hfo2/Pca21.cif`).

## The header

```text
parent: primitive cell, 12 atoms, space group Pbcm (#57); child: 12 atoms = 1 parent cell(s)
atom matching: rms displacement 0.3592 A, max 0.5080 A
```

The **primitive** parent cell and the number of parent cells in the child (`N`). The atom matching is the displacement of each
atom between the parent site and the child, after the best alignment: **rms** is over all atoms, **max** is the largest. These
are the displacements the modes will explain.

If the rms is above 0.4 Å or the maximum above 0.8 Å you get a `large-displacement` or `max-displacement` warning: either the
match is wrong, or the structures are not related by a small distortion.

## Child symmetry

```text
child symmetry: space group Pca2_1 (#29), point group mm2 (4 operations modulo lattice translations); subgroup of the parent point group
  every operation of the child is an operation of the parent (4 of 8; index 2)
```

The second line is the exact test: each of the child's 4 operations is also one of the parent's 8. The **index** is
`parent operations / child operations` (here 2). If it fails you get `not-subgroup-ops`: the child has symmetry the parent lacks,
so this is not its parent (see [Structures that are not nested](../guide/relate.md)).

## Strain

```text
strain (parent Cartesian axes), rigid rotation 90.000 deg removed:
  strain magnitude 0.01584; part not allowed by child symmetry 1.87e-16
  strain irrep 1: dim 1 (fully symmetric), amplitude 0.01584
```

- The rigid rotation between the cells is removed first. A large angle (here 90°) only means the child is described in rotated
  axes.
- The **magnitude** is the size of the symmetric strain `U − I` (dimensionless, 0.016 is 1.6 %). Above 0.06 you get a
  `large-strain` warning: the linearised analysis loses accuracy.
- **Part not allowed by child symmetry** is the strain component the child's own symmetry forbids. It should be ~0. A value
  above `max(0.002, 10 %` of the strain) gives `forbidden-strain`: noise or a wrong alignment.
- The **irreps** split the strain by how it transforms under the parent's point group. "Fully symmetric" is the isotropic (volume)
  part; the others lower the symmetry (ferroelastic strain).

## Modes

```text
[m1] k=(0,0,0) star of 1, GM2- irrep 8 (dim 1, real) on Hf/O: 1.1844
    direction fits isotropy subgroup mm2 (a) -> Pca2_1 (#29) (residual 8.9e-16)
```

`[m1]`
: The mode id, by decreasing amplitude; use it (or the label) in `freeze`, `show` and `explain`.

`k=(0,0,0) star of 1`
: The wavevector (a representative of its star) and how many arms the star has before adding −k. Γ is `(0,0,0)`.

`GM2- irrep 8 (dim 1, real)`
: The label ([how it is decided](labels.md)), DistortKit's own irrep number, its dimension and its Frobenius-Schur type.

`on Hf/O`
: The species that move in this mode.

`1.1844`
: The **amplitude**: root-sum-square displacement (Å) over the whole child supercell. It grows with the number of cells for the
  same per-atom displacement, so compare amplitudes between structures with the same supercell, or use the per-atom rms of the
  site table (below).

`direction fits isotropy subgroup mm2 (a) -> Pca2_1 (#29)`
: For a multi-dimensional irrep the order parameter has a *direction*. If the measured direction lies in the fixed subspace of
  an isotropy subgroup, the report names it, with its order-parameter direction (here `(a)`, the only direction of a 1-D irrep)
  and the child space group **this mode alone** would lead to. The `residual` is the relative misfit; it is accepted below
  5 % (`opd_tol`). If no subgroup fits, the direction is a generic one of lower symmetry.

:::{note}
The space group of the child (from its atoms) can be *lower* than the group any single mode leads to: it is generally the
intersection of the groups of all its modes. Here GM2- alone gives Pca2₁ and GM1+ alone keeps Pbcm, so together they give Pca2₁.
:::

## By site and by atom

```text
  O   4d (x,y,1/4), site symmetry m, 4 atoms (O1-O4): rms |u| = 0.5080
        GM2- 0.9524   GM1+ 0.3539
```

The Wyckoff site of the parent (in the standard setting), the multiplicity, the site symmetry, the atoms on it, and the **rms
displacement per atom** on the site. The second line is the amplitude each mode carries *on that site*. The site amplitudes of a
mode combine into its total amplitude; per-atom contributions of all modes add up to each atom's displacement (tested).
`--atoms` adds the per-atom table.

## Totals and the unexplained remainder

```text
total displacement 1.2443 A; unexplained by the decomposed modes 0.00e+00 A
```

The total is the root-sum-square of the whole displacement. **Unexplained** is what the decomposed modes do not account for,
which should be ~0. Two causes of a non-zero value, and a warning for each:

- `unexplained` (above 10⁻⁴ Å): the decomposition did not cover everything.
- `neglected-modes` (above 5 % of the total): stars with an amplitude below `min_star_amp` (0.002 Å) are not decomposed and are
  reported as a combined number. Typically noise; if it is large, lower the threshold.

## `explain`

`explains 98.62 %` for a group means 98.62 % of the *squared displacement* is invariant under that group: the displacement
pattern is that symmetric to within the tolerance of that rung. The remainder is what breaks the group.

A mode is **allowed** by a group if (at least) 95 % of its squared amplitude is invariant under it. A mode that is allowed after
the primary mode is *symmetry-permitted* there, not *caused* by it.

## `invariants`

**Match %** in the coupling lines is the share of the measured direction of a mode that lies in the span of the forces the
couplings exert on it. 100 % means the direction found in the child is exactly what the coupling induces. A low match on a
*primary* mode is normal: nothing induces it.

## `relate`

The **verdict** is one of: `a>b` or `b>a` (one is a distortion of the other, with the parent named), `isotypic` (same space group
and atoms per cell, differing only in strain or symmetry-preserving displacements), `same`, `siblings` (not nested, but both are
distortions of a common parent), or `unrelated`.

## How far to trust a result

- **Tolerances matter.** The parent is symmetrised at a tolerance, the child's symmetry is found at `--sym-tol`, atoms are paired
  within `--match-tol`. A result that changes when you change them by a factor of two is on the edge: look at the
  [diagnostics](diagnostics.md) and at `explain`'s symmetry ladder.
- **Noise is not hidden.** A noisy child gives many tiny modes at all wavevectors and a P1-ish child symmetry. The symmetry
  ladder of `explain` separates a symmetric core from the remainder.
- **Labels can be ambiguous.** An `ambiguous-label` note means the isotropy fingerprints of two irreps are identical: DistortKit
  lists both and does not guess.
- **The origin changes the signs of labels.** See [Irrep labels](labels.md).
