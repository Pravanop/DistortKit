# Limits

What DistortKit does not do, and where it is slow. These are known and documented, not bugs to be surprised by.

## Structures

- The child must be an **integer supercell** of the parent's primitive cell with the **same atoms**. Vacancies, substitutions and
  partial occupancy are not supported, and occupancy and magnetic (moment) modes are not implemented.
- A **CIF needs explicit symmetry operations**; a CIF with only a space-group symbol is rejected.
- Space-group identification needs an operation set that really is a group. For an off-symmetry structure it stops with that
  reason (raise the tolerance or symmetrise first) instead of guessing.

## Labels

- Labels can be ambiguous, and exist only for irreps whose isotropy fingerprint is in the tables (special k-points and lines).
- The `+`/`-` depends on the origin of the parent. See [Irrep labels](labels.md).

## Speed

- Stars below `min_star_amp` (2×10⁻³ Å) are not decomposed; they are reported as a combined number.
- Stars that need a supercell above 16 cells are only analysed above 0.02 Å.
- A genuinely significant star with a large supercell is slow (`--fast` helps). A 12-dimensional irrep at k=(0,¼,0) of the fluorite
  parent (an 8-cell supercell) does decompose (about a minute for the hafnia Pbca comparison). The same irrep type at k=(¼,0,0)
  of the cubic perovskite (a 64-cell supercell) was not confirmed to finish.

## Related structures (`relate`)

- `relate --common` finds parents by **pseudo-symmetry up to about 0.5 Å**; larger distortions need `--parent`.
- A common parent is only searched for among structures with the same atoms. **Reconstructive pairs** (no common parent at small
  displacement) are not handled.

## Landau invariants

`invariants` works on the **modes found in the analysis** (not on a bare parent plus irrep). It reports terms by multidegree
rather than as explicit polynomials in a standard basis, and does not include strain or gradient terms.

## Phonons

- Only q-points whose star fits in `--max-cells` primitive cells (16 by default) are analysed.
- Irreps larger than `--max-dim` (6) have their subgroups listed only on request, because that can take minutes.
- A degenerate level is judged by the symmetry of its whole subspace, to within 0.1 %. A noisy level that is only roughly along
  a special direction is reported with the lower, more general symmetry (see [Degenerate levels](../guide/phonons.md#degenerate-levels)).
- The trigonal (R3m, (a,a,a)-type) child of a cubic F-lattice parent cannot be named yet; those subgroups are listed as
  "unidentified" with their point group.

## What symmetry cannot tell you

Symmetry says what is **allowed**, not what happens. A mode being allowed by another does not make the coupling large; a
trilinear term does not say which of its three modes drives; and nothing here says which mode is soft, or whether a transition is
first or second order. For that you need the energetics.
