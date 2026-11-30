# Changelog

## Unreleased

- **Fix (phonons):** the child symmetry reported for a degenerate mode no longer depends on the arbitrary vectors of the
  level or on numerical noise. Directions are now chosen from the symmetry of the level's own subspace and judged to 0.1 %,
  instead of fitting an arbitrary vector to 5 %. What changes:
  - the X5+ doublet of the example is now `Pnnm`: it contains exact `Pnnm` directions (checked with spglib) that the earlier
    method missed. It reported `P2_1/c` for the vectors it happened to pick, and `Pnnm` or `Cmce` from loose fits for some
    noisy lattices (4 of 40);
  - the GM5+ triplet at Γ now shows `R-3m` and two `C2/m` directions (before: two `P-1` and a `C2/m` fitted 2.8 % off);
  - a noisy level that is only roughly along a special direction is now reported with the lower, general symmetry.

  Affects `distortkit phonons` and the viewer; the viewer's precomputed example file was regenerated. The adapted
  eigenvectors, signs included, are the same however the file mixes the level and on any machine.
- CI: the Python 3.9 job runs on Ubuntu 24.04 (the newer image has no 3.9).
- Documentation: this Sphinx site, deployed to GitHub Pages under `/docs/`; a new README; docstrings for the whole public API;
  help text for every command-line option; a documentation build in CI.

## 2026-10-30

- Web viewer: bond removal by element pair; symmetry is worked out for the selected mode only.

## 2026-10-22

- Phonon symmetry: the irrep and child space group of every phonon, in the command line (`distortkit phonons`) and in the viewer.

## 2026-10-20

- Added the web phonon viewer (`viewer/`) with GitHub Pages deployment.

## 0.1.0 (2026-10-13)

First public version.

- `compare`: parent/child alignment (cell, origin, atom order), per-wavevector decomposition into irreps with standard labels,
  isotropy subgroups and child space groups, strain, per-site and per-atom displacements, diagnostics.
- `show` and `freeze`: structures with chosen modes or atoms frozen in; mCIF arrow files for VESTA; animated GIFs.
- `relate`: the exact subgroup test, why two structures are not group-subgroup related, and a common parent with a side-by-side
  mode table.
- `explain`: the symmetry ladder and the primary/allowed/independent cascade.
- `invariants`: allowed Landau terms and mode-mode couplings.
- Open space-group and Wyckoff tables, verified against ISOTROPY for all 230 groups and 1731 positions.
- `check` and `symmetrize`: automatic symmetry assignment for a POSCAR without symmetry information.
- Fix (2026-10-13): `unexplained` no longer turns floating-point noise into ~1e-8 (it failed tests on Linux).
