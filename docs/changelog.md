# Changelog

## Unreleased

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
