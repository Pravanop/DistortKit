# Symmetry of phonons

Which irrep does a phonon belong to, and what symmetry does freezing it in lead to? Give `phonons` a phonopy `band.yaml`
(written with `EIGENVECTORS = .TRUE.`). For every q-point and band it reports the irrep of the parent space group, the
isotropy subgroup (child space group) that the mode's direction fits, and, per irrep, every child symmetry it can lead to.

```bash
distortkit phonons examples/hfo2/fluorite_springs_band.yaml --qpoints 5     # the X point
```

```text
q-point 1 (X): (1/2, 0, 1/2)   star of k=(0, 1/2, 1/2), 4-cell supercell
  band   freq (THz)  irrep        dim  child symmetry (direction of this mode)
     1      -3.027  X2-            3  P4_2/nmc (#137)   (a,0,0)
     2       1.716  X5-            6  Pmmn (#59)   (a,0,0,0,0,0)  [adapted]
     4       5.538  X3-            3  P4/nmm (#129)   (a,0,0)
     5       7.207  X1+            3  P4/mmm (#123)   (a,2.174a,0)
     6       7.518  X5+            6  Pnnm (#58)   a fixed direction  [adapted]
```

The first line is the soft mode of cubic hafnia: X2⁻ has an imaginary frequency, and freezing it in gives the tetragonal
P4₂/nmc phase. (An excerpt. The example is a spring model of fluorite HfO₂, not DFT: the right geometry and symmetry, and a
soft X2⁻ mode tuned to about −3 THz, but not real frequencies.)

## How it works

The eigenvector is analysed **as a displacement pattern**. It is turned into a real displacement field on the supercell that
`ModeAnalysis` builds for the star of q, and projected onto the irreps, exactly as `compare` does for a child structure. The
conventions are phonopy's: the phase includes the atomic positions, and eigenvectors are divided by √mass. They are the same
as in the [web viewer](viewer.md).

**Degenerate levels are adapted.** The eigenvectors a phonon code writes for a degenerate level are an arbitrary mixture (a
level can even hold two different irreps), which says nothing about symmetry. `[adapted]` marks bands rotated within their
level into one irrep each, along the directions of the level that have the most symmetry; the rotated eigenvector is saved in
the JSON. See [Degenerate levels](#degenerate-levels) below.

**Checked independently.** Each predicted child space group is compared with what spglib finds for the structure displaced by
that mode (`tests/test_phonons.py`); all nine bands at X agree. At Γ the acoustic modes, which are rigid translations, are
reported as changing nothing (spglib confirms the structure keeps Fm-3m).

## Degenerate levels

(degenerate-levels)=

A degenerate level is a whole *subspace* of order-parameter directions: any vector in it is an equally good eigenvector.
DistortKit therefore decides the symmetry of such a level from the subspace itself, not from whichever vectors the file holds:

1. It intersects the level's subspace with the subspace each isotropy subgroup leaves unchanged, the most symmetric first. A
   direction found this way is **special**: freezing it in gives that higher symmetry. In the example the X5⁻ doublets
   contain two `Pmmn` directions and the X5⁺ doublet two `Pnnm` directions (both confirmed with spglib).
2. What remains has no special direction, and is reported with the symmetry of its own subgroup, with the number of free
   amplitudes ("any direction in a 2-parameter subspace").

The vectors chosen (signs included) depend only on the level's subspace, so the command line, the viewer and different
machines return the same ones, whatever mixture the file holds. For irreps too large to list symmetries (`--max-dim`) the
level is still rotated to such a reproducible set, without claiming a symmetry for it.

The report shows one such choice of directions. A level has infinitely many other combinations, and the table "every irrep
and the child symmetries it can lead to" lists all the symmetries the irrep allows.

A direction counts as lying in a symmetry's subspace only within **0.1 %** (`DEGENERATE_TOL`, the sine of the angle), much
tighter than the 5 % `--opd-tol` used for single modes. With a loose tolerance an arbitrary vector of a level can land near a
higher-symmetry direction, and numerical noise alone could change the reported child symmetry. The price: in a noisy
calculation, a level that is only *roughly* aligned with a special direction is reported with the lower, more general
symmetry. Where the vectors of a level cannot be rotated (complex eigenvectors, at q not equivalent to −q), the same tight
tolerance is applied to the vectors as they are.

The numbers inside an order-parameter direction, such as `(a,2.17a,0)`, are written in the irrep's internal basis, which
is not fixed for every irrep: they can differ from one run or machine to another, while the space group and the number of free
amplitudes do not. A direction too long to print is shown as "a fixed direction" (or "any direction in a n-parameter
subspace").

## Limits

- Only q-points whose star fits in `--max-cells` primitive cells (default 16) are analysed. The others are listed as skipped,
  with the reason (W of an fcc cell needs 32).
- Irreps larger than `--max-dim` (default 6) are assigned to modes, but their subgroups are not enumerated, because that can
  take minutes.
- For a degenerate multiplet the direction is only defined up to the multiplet, so the list of subgroups of the irrep is the
  answer. Which one is realised depends on which combination condenses.
- Stable modes do not condense by themselves; only unstable ones (imaginary frequency) drive a transition.
- `spacegroup.identify` cannot yet name the trigonal (R3m, (a,a,a)-type) child of a cubic F-lattice parent: those subgroups
  are listed as "unidentified" with their point group, and irrep labels at the zone centre and L of such parents are missing
  for the same reason.

## Options

| Option | Default | Meaning |
|---|---|---|
| `--qpoints 5,15` | all | only these q-points (1-based, as printed) |
| `--max-cells` | 16 | skip q-points whose star needs a larger supercell |
| `--max-dim` | 6 | do not enumerate isotropy subgroups of irreps larger than this |
| `--opd-tol` | 0.05 | how closely a single (non-degenerate) mode's direction must match an isotropy subgroup; degenerate levels use 0.001 |
| `--no-subgroups` | off | do not list every irrep's isotropy subgroups |
| `--no-labels` | off | skip standard irrep labels (faster) |
| `--no-mass-scale` | off | the eigenvectors are already displacements |
| `--lattice-phase` | off | eigenvectors use lattice-translation phases only |
| `--out` | `<bandfile>_symmetry.json` | where to write the JSON |
| `--json` | off | print the JSON instead of the text report |

The JSON has the same content as plain data: stars with their irreps and subgroups, and per q-point and band the irrep,
weights, direction, subgroup and, for adapted bands, the eigenvector. The web viewer can open it, but it does not need to,
because it runs this analysis itself, in the browser, for any q-point you ask about.
`tools/make_fluorite_bands.py` regenerates the example file (it needs phonopy).

## From Python

```python
from distortkit.phonons import PhononSymmetry, read_band_yaml

bd = read_band_yaml("examples/hfo2/fluorite_springs_band.yaml")
ps = PhononSymmetry(bd.structure)
for m in ps.classify(bd.qpts[4], bd.eig[4], bd.freq[4], masses=bd.masses, q_index=4)[:3]:      # q-point 5, the X point
    print(m.band + 1, round(m.freq, 3), m.label, m.dim)
```

See {py:class}`distortkit.phonons.PhononSymmetry` and {py:func}`distortkit.phonons.analyze_band_yaml`.
