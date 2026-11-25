# Building structures along a distortion

After [`compare`](analyze.md) you know which modes the distortion contains. `freeze` writes structures with any of them,
or any atoms within them, frozen in at an amplitude you choose. This is the step for input files to DFT calculations,
double-well scans and "what does this mode alone do" experiments.

You can only choose what to freeze *after* reading the analysis, so it is a second step that reads the analysis file:

```bash
distortkit show   Pca21_analysis.json          # the legend: modes, atoms, Wyckoff sites, how to select
distortkit freeze Pca21_analysis.json [what to freeze] [how far] [format]
```

## Choosing what to freeze

The names are the ones in the report; `show` prints them.

| You want | Option |
|---|---|
| one mode | `--modes GM2-` (or its id: `--modes m1`) |
| two or more modes together | `--modes GM2-,GM1+` |
| every mode | `--modes all` (`rest` is the displacement in no listed mode, `child` is all + rest: the child itself) |
| certain atoms only | `--atoms Hf`, `Hf1,O3`, `O1-O4`, `O@4c` (a species at a Wyckoff site), `@4d`, or `s2` (site number) |
| leave atoms out | `--not-atoms O5` |
| certain atoms *within* a mode | `--part 'GM2-:Hf'` |
| different atoms or amplitudes per mode | `--part 'GM2-:Hf' --part 'GM1+:O*0.5'` |
| certain atoms, several modes | `--modes GM2-,GM1+ --atoms Hf` |

A **part** is `MODE[:ATOMS][*SCALE | =AMPLITUDE]`:

- `*0.5` takes half of the amplitude found in the child; a negative scale reverses the mode (the opposite domain),
- `=0.8` sets the part's root-sum-square amplitude to 0.8 Å.

## How far: amplitude and number of structures

```bash
distortkit freeze an.json --modes GM2- --amplitude 1.0 -n 5
```

builds 5 structures evenly spaced from `--start` (default 0, the parent) to a final amplitude of 1.0 Å. The amplitude is
the root-sum-square size of whatever you selected: the same quantity the report calls amplitude. For several modes or parts
the ratio between them is kept.

- A double-well scan through the parent into the opposite domain: `--start -1.0 --amplitude 1.0 -n 9`.
- In a terminal, if you leave these out, `freeze` **asks**, showing the amplitude found in the child as the default. In
  scripts it builds one structure at the amplitude found in the child (`--amplitude found`).
- Advanced: `--scales -1,0,0.5,1` takes fractions of the child's amplitude instead.
- `--cell parent` (default) keeps the undistorted lattice; `--cell child` strains it by the child's strain times the same fraction.

## Many structures in one go

| Option | Builds |
|---|---|
| `--each mode` | one structure per mode |
| `--each site` | all modes, one Wyckoff site at a time |
| `--each species` / `--each atom` | one species / one atom at a time |
| `--pairs` | every pair of modes |
| `--cumulative` | m1, then m1+m2, then m1+m2+m3 ... |
| `--combinations [--max-size 2]` | every combination of modes |

These combine with `--modes` and `--atoms`, which restrict them.

## Output

`--format poscar|cif|both` writes into `--outdir` (default: `frozen/` next to the analysis). The CIFs carry the detected
symmetry operations, so they can go straight back into `compare`. A `manifest.txt` and `manifest.json` list every file with
its recipe, scale, displacement size and **space group**:

```text
file                                           recipe                                 amp(A)  x found     rms     max  space group
Pca21_01_GM2-_A0.000.vasp                      modes GM2-                            +0.0000    0.000  0.0000  0.0000  Pbcm (#57)
Pca21_01_GM2-_A0.400.vasp                      modes GM2-                            +0.4000    0.338  0.1155  0.1608  Pca2_1 (#29)
Pca21_01_GM2-_A0.800.vasp                      modes GM2-                            +0.8000    0.675  0.2309  0.3216  Pca2_1 (#29)
```

The polar mode alone gives Pca2₁; the totally symmetric one keeps Pbcm. Atoms are written in the legend's order (species
grouped), so files can be compared atom by atom.

## More examples

```bash
distortkit freeze an.json --each mode                                  # one structure per mode
distortkit freeze an.json --modes all --atoms Hf                       # certain atoms, all modes
distortkit freeze an.json --part 'GM2-:Hf' --part 'GM1+:O*0.5'
distortkit freeze an.json --modes GM2- --start -0.8 --amplitude 0.8 -n 9 --format both
```

## From Python

```python
from distortkit.freeze import Freezer, enumerate_recipes, run

fz = Freezer.load("an.json")
structure, info = fz.build(["GM2-:Hf", "GM1+:O*0.5"], scale=0.5)     # one structure; info has rss, rms, max displacement
run(fz, enumerate_recipes(fz, modes=["GM2-"]), amplitude=1.0, n=5, outdir="out")   # what the command does
```

See {py:class}`distortkit.freeze.Freezer` and {py:func}`distortkit.freeze.run`.
