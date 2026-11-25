# Python API

The public modules, grouped by what they are for. Everything is importable from its module; the most common entry points are
also available at the top level (`from distortkit import analyze, compare, read_structure, ModeAnalysis, Structure, ...`).
For worked examples see [Use it from Python](../../guide/python.md).

```{toctree}
:maxdepth: 1

analysis
relations
distortions
symmetry
phonons
```

| Page | Modules |
|---|---|
| {doc}`Analysis <analysis>` | `pipeline`, `compare`, `modes`, `labels`, `checks` |
| {doc}`Relations and meaning <relations>` | `relate`, `subgroup`, `pseudo`, `explain`, `invariants` |
| {doc}`Building and drawing <distortions>` | `freeze`, `animate` |
| {doc}`Structures and symmetry <symmetry>` | `structure`, `io`, `symmetry`, `spacegroup`, `wyckoff`, `symmetrize`, `isodata`, `irreps`, `external` |
| {doc}`Phonons <phonons>` | `phonons` |

## Top-level names

```text
distortkit.analyze            whole pipeline from two files
distortkit.compare            mode and strain analysis of two Structures
distortkit.read_structure     JSON / POSCAR / CIF reader
distortkit.Structure          the structure container
distortkit.ModeAnalysis       irreps at one k-point
distortkit.symmetrize         give a structure explicit symmetry
distortkit.find_symmetry      symmetry operations of a structure
distortkit.to_primitive       reduce to a primitive cell
distortkit.point_group_name   point group of a set of rotations
distortkit.identify_space_group   identify a space group from its operations
```
