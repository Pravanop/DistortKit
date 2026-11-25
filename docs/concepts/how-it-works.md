# How it works

`distortkit compare` runs a pipeline. Each stage has a module you can call on its own (see the
[API reference](../reference/api/index.md)).

## 1. Checks (`checks`)

Before anything else: does the file exist and have content, does it carry symmetry operations, are the element symbols valid,
is the cell singular or very skewed, are atoms overlapping or very close? Then the parent's symmetry is tested at several
tolerances (it warns when the parent *gains* symmetry at a larger tolerance, meaning its coordinates are slightly off-symmetry,
or when it is P1), and the pair is tested for a consistent composition and atom count. After the comparison come checks on the
result: large displacement or strain, strain the child's own symmetry forbids, a child that is not a subgroup of the parent,
displacement hidden in skipped stars, any unexplained remainder, and ambiguous or missing labels. See [Diagnostics](diagnostics.md).

## 2. Symmetrise (`symmetrize`)

If the parent file has no symmetry operations, pymatgen's `SpacegroupAnalyzer` is run in the pymatgen interpreter at several
tolerances; with `--symprec auto` (the default) the one with the highest symmetry up to 0.1 Å is used and reported. The symmetry is
assigned **in your own setting and origin**: positions are averaged over the operations in place and written as
`<name>_symmetrized.cif` with explicit operations. (`standardize=True` in the API returns pymatgen's refined standard-setting
cell instead, but that moves the origin, which changes the `+`/`-` of irrep labels.)

## 3. Space group (`spacegroup`)

The 230 groups come from `tables/space_groups.json`. A structure's operations are matched to one of them by an affine search
(a basis change `P` and an origin `p`) using rotations, origin-independent screw and glide parts, and an exact Smith-normal-form
solve for the origin. No spglib is involved at run time. All 230 groups are recovered from random cells and origins in the
tests.

## 4. Cell relation and atom matching (`compare`)

The child's lattice is related to the parent's primitive lattice by an **integer matrix** `M` (the supercell), found from
lattice metrics alone, so the child may be rotated or described in another setting. Candidate matrices are sorted by strain.
For each, the atoms are paired with the parent's atoms (anchoring on the rarest species, then iterating on the origin) and the
best pairing by rms displacement is kept. Among pairings of similar quality, the tightest one in which **every symmetry
operation of the child is an operation of the parent** is preferred (see [Structures that are not nested](../guide/relate.md)).
The origin is chosen so that the net displacement is zero.

## 5. Modes (`compare`, `modes`)

The displacement of each atom from its parent site is a vector field on the child's supercell. All wavevectors of that
supercell are grouped into **stars** under the parent's point group. For each star, a `ModeAnalysis` builds the **real
irreps** of the parent's space group on the real Fourier space of the star and its negative (irreps are split by taking the
commutant of the representation and diagonalising a random element of it, so no character tables are read), and the
displacement field is projected onto them.

Each result is an irrep with its amplitude (root-sum-square over the supercell), the species that carry it, and its direction in
irrep space. The direction is rotated into a **canonical order-parameter basis** and matched to the **isotropy subgroups** of
the irrep (the symmetries kept when the order parameter points in particular directions); the subgroup whose fixed subspace
contains the measured direction, within `opd_tol`, is reported with the child space group it leads to.

## 6. Labels (`labels`)

The irrep is named (X5+, R4+...) by comparing its *fingerprint* with the ISOTROPY tables. See [Irrep labels](labels.md).

## 7. Strain

The lattice map `F` between parent and child is split by a **polar decomposition** `F = R U`. The rigid rotation `R` is removed
and the strain is `U − I`, expressed in the parent's Cartesian axes. It is decomposed into the irreps of the parent's point group.

## 8. The child's symmetry

The child's own symmetry is found on its primitive cell and compared with the parent's operation by operation. The result is the
`every operation of the child is an operation of the parent (4 of 8; index 2)` line, and the `not-subgroup-ops` error when it
fails.

## From modes to meaning

The other commands work on the result:

- [`explain`](../guide/explain.md) lets the parent's operations act on the displacement field to find how much each symmetry
  explains, and which mode drives which.
- [`invariants`](../guide/invariants.md) finds the polynomial invariants of the modes' order-parameter spaces: the allowed
  Landau terms.
- [`relate`](../guide/relate.md) runs steps 4 and 8 in both directions, and searches for a common parent by pseudo-symmetry.
