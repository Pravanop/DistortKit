# Conventions

These are fixed throughout, and tested.

## Wavevectors

**k** is in fractional coordinates of the reciprocal basis of the *primitive* cell you pass in. `compare` finds the
supercell's k-points itself. The low-level `ModeAnalysis` requires a primitive cell (use `to_primitive`, or `--primitive`
on the single-k commands).

## Amplitude

An amplitude is a **root-sum-square displacement (Å) over the child supercell**, measured on the *undeformed* parent lattice.
Squared amplitudes of all modes add up to the squared total displacement (Parseval), and a mode's amplitude is the
root-sum-square of its site amplitudes. Because it sums over the whole supercell, an amplitude grows with the number of
cells for the same per-atom displacement; per-atom values (the rms in the Wyckoff-site table) are independent of cell size.

## Strain

The strain is `U − I` from `F = R U`, a symmetric 3×3 matrix in the parent's Cartesian axes, with the rigid rotation removed.

## Origin of the displacement

The origin is chosen so that the **net displacement is zero**: a rigid translation of the whole crystal is not a distortion.

## Settings and origins of the space groups

Space groups use the International Tables **default setting**: origin choice 2 for the 24 groups that have two origins, hexagonal
axes for rhombohedral groups, unique axis b for monoclinic groups. Child space-group symbols follow the same default.

## Operations and matrices

A symmetry operation is `x' = R x + t` on fractional coordinates written as column vectors, with `R` an integer matrix and `t`
reduced into [0, 1). Lattices are stored as rows (one lattice vector per row). A supercell matrix `M` has the child's lattice
vectors as rows, in the basis of the parent's primitive cell.

## Atom labels

Atoms of the child are labelled by species and order of appearance in the parent's primitive cell and the supercell's cells
(`Hf1`, `Hf2`, `O1` ...). `distortkit show` prints the labels together with each atom's parent position.

## Wyckoff letters

Letters follow the International Tables as returned by spglib. For groups with a large normaliser (P2 is the extreme case) the
letters a structure's special positions get depend on the origin and basis choice: which axis of P2 is called `1a` is a
convention. See [Data tables](../reference/tables.md).
