# Quickstart

Ten minutes, six commands, on a real case: the ferroelectric distortion of hafnia (HfO₂) from a centrosymmetric parent
(space group Pbcm) to the polar child (Pca2₁). The files are in the `examples/hfo2/` folder of the repository
(`git clone https://github.com/Pravanop/DistortKit`); run everything from the repository root.

## 1. Compare the child with its parent

```bash
distortkit compare examples/hfo2/Pbcm.cif examples/hfo2/Pca21.cif
```

```text
parent: primitive cell, 12 atoms, space group Pbcm (#57); child: 12 atoms = 1 parent cell(s)
atom matching: rms displacement 0.3592 A, max 0.5080 A
child symmetry: space group Pca2_1 (#29), point group mm2 (4 operations modulo lattice translations); subgroup of the parent point group
  every operation of the child is an operation of the parent (4 of 8; index 2)

strain (parent Cartesian axes), rigid rotation 90.000 deg removed:
   +0.01058 -0.00000 -0.00000
   -0.00000 -0.00321 -0.00000
   -0.00000 -0.00000 +0.01134
  strain magnitude 0.01584; part not allowed by child symmetry 1.87e-16

displacement modes (amplitude = root-sum-square over the 1-cell supercell, A):
  [m1] k=(0,0,0) star of 1, GM2- irrep 8 (dim 1, real) on Hf/O: 1.1844
      direction fits isotropy subgroup mm2 (a) -> Pca2_1 (#29) (residual 8.9e-16)
  [m2] k=(0,0,0) star of 1, GM1+ irrep 4 (dim 1, real) on Hf/O: 0.3815
      direction fits isotropy subgroup mmm (a) -> Pbcm (#57) (residual 3.1e-15)
```

(The report is longer; this is the core.) Read it as: the child is a distortion of the parent with **two** modes. `GM2-`
is a polar zone-centre mode, 1.18 Å in size, and it alone takes Pbcm to **Pca2₁**. `GM1+` is fully symmetric: on its own it
keeps Pbcm. The cell is strained by about 1.6 %.
[Interpreting results](concepts/interpreting.md) explains every line.

`compare` also saved `examples/hfo2/Pca21_analysis.json`. The next commands read that file.

## 2. See what you can select

```bash
distortkit show examples/hfo2/Pca21_analysis.json
```

```text
MODES   (select with the label or the id)
  m1   GM2-         k=(0,0,0)    1.1844 A   on Hf/O      -> Pca2_1 (#29)
  m2   GM1+         k=(0,0,0)    0.3815 A   on Hf/O      -> Pbcm (#57)
  rest              displacement not in any listed mode (0.0000 A)
  all               every listed mode
  child             all + rest = the child itself

SITES   (Wyckoff sites of the parent)
  s1  Hf  4d  (x,y,1/4)      site symmetry m     atoms Hf1-Hf4
  s2  O   4d  (x,y,1/4)      site symmetry m     atoms O1-O4
  s3  O   4c  (x,1/4,0)      site symmetry 2     atoms O5-O8
```

The legend lists the names you can use to pick modes, atoms and Wyckoff sites in the next step.

## 3. Build structures along the distortion

Freeze only the polar mode and scan it from the parent up to 0.8 Å in three steps:

```bash
distortkit freeze examples/hfo2/Pca21_analysis.json --modes GM2- --amplitude 0.8 -n 3
```

```text
file                                           recipe                                 amp(A)  x found     rms     max  space group
Pca21_01_GM2-_A0.000.vasp                      modes GM2-                            +0.0000    0.000  0.0000  0.0000  Pbcm (#57)
Pca21_01_GM2-_A0.400.vasp                      modes GM2-                            +0.4000    0.338  0.1155  0.1608  Pca2_1 (#29)
Pca21_01_GM2-_A0.800.vasp                      modes GM2-                            +0.8000    0.675  0.2309  0.3216  Pca2_1 (#29)
```

Three POSCARs appear in `frozen/` next to the analysis, with the space group of each. The parent keeps Pbcm; any amount of
the polar mode gives Pca2₁. [Building structures](guide/freeze.md) covers selecting atoms, several modes at once, scans
through the parent into the opposite domain, and CIF output.

## 4. Draw it

```bash
distortkit show examples/hfo2/Pca21_analysis.json --mcif --modes GM2-          # arrows for VESTA
distortkit show examples/hfo2/Pca21_analysis.json --gif  --modes GM2- --fraction 100%   # animated GIF
```

See [Arrows in VESTA](guide/arrows.md) and [Animations](guide/animations.md).

## 5. Ask what the symmetry says

Here the parent is the cubic fluorite structure (Fm-3m) and the child is the same Pca2₁ phase, a more interesting
pathway with five modes:

```bash
distortkit explain examples/hfo2/fluorite_to_Pca21_analysis.json
```

```text
level 1: m1 X5+ (1.2925 A) is PRIMARY
   symmetry kept: Pbca (#61)  (8 elements)
level 2: m2 X2- (0.9744 A) is INDEPENDENT (not allowed by X5+ alone)
   symmetry kept: Pca2_1 (#29)  (4 elements)
   allowed once X5+ + X2- is frozen: m3 GM4- (0.4463 A), m4 X5- (0.4035 A), m5 X3- (0.1702 A)
```

The X5⁺ mode takes Fm-3m to Pbca, X2⁻ then takes that to Pca2₁, and only with both frozen are the polar GM4⁻ mode and the
others symmetry-allowed. `distortkit invariants` shows the corresponding Landau coupling: the trilinear term X5⁺·X2⁻·GM4⁻.
See [Which mode drives which](guide/explain.md) and [Landau invariants](guide/invariants.md).

## 6. When the two structures are not nested

```bash
distortkit relate examples/hfo2/Pca21.cif examples/hfo2/Pbca.cif --parent examples/hfo2/fluorite_Fm-3m.cif
```

Pca2₁ and Pbca are not group-subgroup related, but both are distortions of fluorite. `relate` checks this operation by
operation and prints their modes side by side. See [Structures that are not nested](guide/relate.md).

## Where next

- [Analysing a distortion](guide/analyze.md): all the options of `compare`, input formats, and structures without symmetry information.
- [Use it from Python](guide/python.md): the same analyses as function calls.
- [Interpreting results](concepts/interpreting.md): what every number means and how far to trust it.
