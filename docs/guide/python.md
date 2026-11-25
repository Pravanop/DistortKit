# Use it from Python

Everything the command line does is a function call: the CLI is a thin wrapper over the Python API. This page shows the
calls; every code block on it is run by the test suite, so they work as written (from the repository root, where
`examples/` is).

| Command | Python |
|---|---|
| `compare` | {py:func}`distortkit.pipeline.analyze` (files) or {py:func}`distortkit.compare.compare` (`Structure` objects) |
| `show`, `freeze` | {py:class}`distortkit.freeze.Freezer` (`build`, `legend`), {py:func}`distortkit.freeze.run`, {py:func}`distortkit.freeze.run_mcif`, {py:func}`distortkit.animate.run_gif` |
| `relate` | {py:func}`distortkit.relate.relate` |
| `explain` | {py:func}`distortkit.explain.report`, `ladder`, `cascade` |
| `invariants` | {py:func}`distortkit.invariants.compute` |
| `modes`, `isotropy`, `distort` | {py:class}`distortkit.modes.ModeAnalysis` (irreps at one k-point) |
| `phonons` | {py:class}`distortkit.phonons.PhononSymmetry`, {py:func}`distortkit.phonons.analyze_band_yaml` |
| `symmetrize`, `check` | {py:func}`distortkit.symmetrize.symmetrize`, {py:mod}`distortkit.checks` |

## A tour

```python
from fractions import Fraction
from distortkit import analyze, compare, read_structure, ModeAnalysis, Structure
from distortkit.freeze import Freezer
from distortkit.relate import relate
from distortkit import explain, invariants

H = "examples/hfo2/"

# 1. parent + child files -> the full analysis (what `distortkit compare` prints)
res = analyze(H + "Pbcm.cif", H + "Pca21.cif")         # POSCAR / CIF / JSON; a parent without symmetry info is symmetrised
print(res.report(min_amp=0.05))
cmp = res.comparison                                    # the result object
print(cmp.parent_sg.label(), "->", cmp.child_sg.label())          # Pbcm (#57) -> Pca2_1 (#29)
for m in cmp.modes:                                     # symmetry-adapted modes, largest first
    name = m.label.text if m.label is not None and m.label.candidates else f"irrep{m.irrep.index}"
    print(m.id, name, ",".join(map(str, m.k)), f"{m.amplitude:.4f} A")      # m1 GM2- 0,0,0 1.1844 A

# 2. the same from Structure objects; save the analysis for the steps below
parent, child = read_structure(H + "Pbcm.cif"), read_structure(H + "Pca21.cif")
cmp = compare(parent, child)                            # strain, modes, atoms: cmp.strain, cmp.modes, cmp.atom_rows() ...
cmp.save("analysis.json")

# 3. build structures along the distortion
fz = Freezer.load("analysis.json")
print(fz.legend())                                      # the modes, sites and atoms you can select
half, info = fz.build(["GM2-*0.5"])                     # polar mode at half the amplitude found in the child
with open("POSCAR_half", "w") as fh:
    fh.write(half.to_poscar())                          # or half.to_cif()

# 4. how are two structures related? (group-subgroup either way, why not, a common parent)
rel = relate(parent, child, names=("Pbcm", "Pca21"))
print(rel.verdict, rel.ab.ops.summary())                # a>b: every operation of the child is an operation of the parent ...

# 5. what does each symmetry explain, which modes drive which, which couplings are allowed
fz = Freezer.load(H + "fluorite_to_Pca21_analysis.json")
text, ladder, cascade = explain.report(fz)
print([(lv.driver_name, lv.sg.label()) for lv in cascade.levels])   # [('X5+', 'Pbca (#61)'), ('X2-', 'Pca2_1 (#29)')]
inv = invariants.compute(fz, ["X5+", "X2-", "GM4-"])
print([inv.term_name(t.degrees) for t in inv.terms if sum(t.degrees) == 3 and t.n_new])   # ['X5+ X2- GM4-', 'X5+^3']

# 6. low level: the irreps at one k-point of a parent, and a child frozen from one of them
parent = Structure.from_json("examples/srtio3_cubic.json")
ma = ModeAnalysis(parent, (Fraction(1, 2),) * 3)        # the R point
print(ma.space_group().label(), [(ir.index, ir.dim) for ir in ma.irreps])
ir = ma.irreps[4]                                       # the 3-dimensional oxygen tilt irrep (index 5 in `distortkit modes`)
iso = ma.isotropy_subgroups(ir)[0]                      # first isotropy subgroup (order-parameter direction iso.opd)
tilted = ma.child_structure(ma.displacement(ir, iso.opd), 0.5)      # amplitude in Angstrom
print(iso.point_group, ma.child_space_group(iso).label())           # 4/mmm I4/mcm (#140)
```

## What a comparison contains

`analyze` returns an {py:class}`~distortkit.pipeline.Analysis`; its `comparison` is a {py:class}`~distortkit.compare.Comparison`.
The result objects hold plain numpy arrays and dataclasses, so they plug into your own scripts.

| Attribute | What it is |
|---|---|
| `parent_sg`, `child_sg` | space groups (`.number`, `.symbol`, `.label()`) |
| `modes` | list of {py:class}`~distortkit.compare.ModeResult`, largest first: `id`, `label`, `k`, `amplitude`, `irrep`, `best_subgroup`, `atom_displacements` |
| `strain` | symmetric 3×3 strain in the parent's Cartesian axes |
| `displacement_cart` | array `(n_prim, n_cells, 3)`: the displacement of every atom (Å) |
| `sites` | Wyckoff sites of the parent's atoms |
| `ops_check` | the exact subgroup test (every operation of the child an operation of the parent?) |
| `findings` | diagnostics: see [Diagnostics](../concepts/diagnostics.md) |

```python
from distortkit import analyze

res = analyze("examples/hfo2/Pbcm.cif", "examples/hfo2/Pca21.cif")
cmp = res.comparison
print(res.ok)                                           # True: no errors in the checks
print([f.code for f in res.findings + cmp.findings])    # the diagnostics, by code
print(cmp.displacement_cart.shape)                      # (12, 1, 3): 12 atoms, 1 cell
row = cmp.atom_rows()[0]                                # one dictionary per atom
print(row["atom"], row["site"], round(row["norm"], 3))  # Hf1 4d (x,y,1/4) 0.241
data = cmp.to_dict()                                    # everything in plain Python types (the CLI's --json)
```

`cmp.save(path)` writes the analysis file that {py:class}`~distortkit.freeze.Freezer` loads, so the same file serves
the command line and your scripts.

## Structures

{py:class}`distortkit.structure.Structure` is a small dataclass: `lattice` (rows are vectors, Å), `frac` (fractional coordinates),
`species`.

```python
from distortkit import Structure, read_structure

s = read_structure("examples/hfo2/Pca21.cif")           # JSON, POSCAR/CONTCAR, or CIF with explicit symmetry operations
print(len(s), [round(float(x), 3) for x in s.lattice_parameters[:3]], round(s.volume, 1))      # 12 [5.266, 5.046, 5.076] 134.9
poscar = s.to_poscar("my title")                        # VASP text; s.to_cif() writes P1
cubic = Structure.from_parameters(3.905, 3.905, 3.905, 90, 90, 90, [[0, 0, 0]], ["Ti"])
print(cubic.cart.shape)                                # (1, 3)
```

## Symmetry helpers

```python
from distortkit import find_symmetry, identify_space_group, to_primitive, read_structure

s = read_structure("examples/hfo2/Pbcm.cif")
prim, B = to_primitive(s, 1e-3)                         # primitive cell and the basis change
ops = find_symmetry(prim, 1e-3)                         # [(R, t)]: integer rotation, fractional translation
print(len(ops), identify_space_group(ops, prim.lattice).label())     # 8 Pbcm (#57)
```

## Phonons

```python
from distortkit.phonons import PhononSymmetry, read_band_yaml

bd = read_band_yaml("examples/hfo2/fluorite_springs_band.yaml")
ps = PhononSymmetry(bd.structure)
for m in ps.classify(bd.qpts[4], bd.eig[4], bd.freq[4], masses=bd.masses, q_index=4)[:3]:      # q-point 5, the X point
    print(m.band + 1, round(m.freq, 3), m.label, m.dim)
```

## Where the full signatures are

The [API reference](../reference/api/index.md) lists every public function, class and method with its arguments.
