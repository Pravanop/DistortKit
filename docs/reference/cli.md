# Command line

The `distortkit` command (or `python3 -m distortkit`) has one subcommand per task. This page is generated from the program's own
help, so it is always current. (The long examples in `freeze --help` are in [Building structures](../guide/freeze.md).) Guides with examples: [Analysing a distortion](../guide/analyze.md),
[Building structures](../guide/freeze.md), [Structures that are not nested](../guide/relate.md),
[Which mode drives which](../guide/explain.md), [Landau invariants](../guide/invariants.md),
[Symmetry of phonons](../guide/phonons.md).

| Command | Does |
|---|---|
| `compare` | mode and strain analysis of a child relative to its parent; saves the analysis file |
| `show` | list the modes, atoms and sites of an analysis; with `--mcif` or `--gif`, write arrow files or animations |
| `freeze` | write POSCAR/CIF files with chosen modes and atoms frozen in |
| `relate` | how two structures are related; a common parent for structures that are not nested |
| `explain` | how much of the distortion each symmetry explains; which modes drive which |
| `invariants` | allowed Landau terms and couplings of the modes |
| `phonons` | irrep and resulting symmetry of every phonon of a phonopy `band.yaml` |
| `check` | sanity checks on a structure file, and its space group against the tolerance |
| `symmetrize` | give a structure explicit symmetry and write an idealised CIF |
| `info` | symmetry and primitive cell of a structure |
| `modes`, `isotropy`, `distort`, `decompose` | the single-k-point tools: list irreps, list their isotropy subgroups, write a distorted child, decompose a child |

```{eval-rst}
.. argparse::
   :module: _clidocs
   :func: parser
   :prog: distortkit
```
