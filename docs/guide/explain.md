# Which mode drives which

`distortkit explain analysis.json` reads the analysis that [`compare`](analyze.md) saved and answers two questions about the
distortion it describes.

```bash
distortkit explain examples/hfo2/fluorite_to_Pca21_analysis.json
```

It works by letting the parent's operations **act on the child's displacement field**: an operation sends each atom to an
equivalent parent site and rotates its displacement. Averaging over a group H keeps exactly the part of the distortion that
H allows; the rest breaks H.

## 1. How much does each symmetry explain?

The *symmetry ladder*. For each tolerance, the largest group the **whole** displacement pattern obeys to within that
tolerance, its space group, the share of the squared displacement it explains, and the remainder (rms per atom and in
total) with the modes that carry it.

- A clean child shows its own group at 100 %.
- A relaxed or noisy child shows a symmetric core plus a small remainder. For example, a tilted perovskite with noise:
  P1 at 10⁻⁴ Å, then 98.6 % explained by Ima2, then 95.3 % by I4/mcm, and at 0.4 Å the parent itself, explaining nothing.
- The lines "breaking Ima2: irrep2 (m2) 0.020 of 0.056 Å" say *where* the extra distortion is.

## 2. Which mode drives which

The *cascade*. The largest mode is the **primary** one. The operations that leave it unchanged form its isotropy subgroup
H₁; every mode whose displacement H₁ permits is **allowed** by it. A mode H₁ does not permit is **independent**: it needs
its own order parameter, which cuts the symmetry further, and the next modes become allowed once both are frozen. The
cascade ends at the child's group.

```text
level 1: m1 X5+ (1.2925 A) is PRIMARY
   symmetry kept: Pbca (#61)  (8 elements)
level 2: m2 X2- (0.9744 A) is INDEPENDENT (not allowed by X5+ alone)
   symmetry kept: Pca2_1 (#29)  (4 elements)
   allowed once X5+ + X2- is frozen: m3 GM4- (0.4463 A), m4 X5- (0.4035 A), m5 X3- (0.1702 A)
child: Pca2_1 (#29) (4 elements)
```

Fluorite hafnia: X5⁺ takes Fm-3m to Pbca; X2⁻ then takes Pbca to Pca2₁; only with both frozen are the polar GM4⁻ mode and the
others symmetry-allowed.

`--primary X2-` makes a different mode the first driver. For the same example it gives Fm-3m → P4₂/nmc → Pca2₁, the route
through the tetragonal phase. Modes allowed by the full group (e.g. GM1⁺) are listed as *fully symmetric*.

:::{important}
"Allowed" means the symmetry **permits** the mode and its coupling. It does not mean the coupling is large. Which mode is
actually unstable is a question for the energetics, not for symmetry.
:::

## Options

| Option | Default | Meaning |
|---|---|---|
| `--tols` | 1e-4,3e-3,0.01,0.03,0.1,0.2,0.4 | tolerances (Å) of the symmetry ladder |
| `--primary` | auto | modes to use as drivers, in order (labels or ids) |
| `--min-amp` | 0.02 Å | ignore modes below this amplitude, which keeps noise out of the cascade |
| `--allowed-share` | 95 % | share of a mode's squared amplitude a group must permit for the mode to count as allowed by it |
| `--opd-tol` | 5 % | an operation counts as leaving a mode unchanged if it moves no atom by more than this fraction of the mode's largest displacement |
| `--json` | off | the tables as JSON |

Only the parent operations that map the child's supercell lattice onto itself take part: others would carry the child into a
different domain. If the result depends on `--opd-tol`, check it with a tighter value (a mode whose direction fits its
isotropy subgroup only loosely makes a step of the cascade sensitive to this tolerance).

## From Python

```python
from distortkit.freeze import Freezer
from distortkit import explain

fz = Freezer.load("fluorite_to_Pca21_analysis.json")
text, ladder, cascade = explain.report(fz)
print([(lv.driver_name, lv.sg.label()) for lv in cascade.levels])
# [('X5+', 'Pbca (#61)'), ('X2-', 'Pca2_1 (#29)')]
```

See {py:func}`distortkit.explain.report`, {py:func}`distortkit.explain.ladder` and {py:func}`distortkit.explain.cascade`.
