# Structures that are not nested

`distortkit relate A B` says how two structures are related, in either order and in any setting, and what to do when they
are **not** group-subgroup related.

```bash
distortkit relate A.cif B.cif                          # diagnosis only
distortkit relate A.cif B.cif --common                 # + search for a common parent and compare both against it
distortkit relate A.cif B.cif --parent aristotype.cif  # + use this structure as a candidate common parent
```

There are three situations, and `relate` tells you which one you are in.

## 1. One is a distortion of the other

```text
Pbcm as parent of Pca21: yes. 1 parent cell(s); rms displacement 0.359 A, max 0.508 A, strain 0.016; every operation of the child is an operation of the parent (4 of 8; index 2)
Pca21 as parent of Pbcm: no. The structures overlay (1 parent cell(s); rms 0.363 A, max 0.513 A, strain 0.016) but 4 operation(s) of the child are NOT operations of the parent
    not in the parent [rotation]: (-x,-y,-z+0.904) has a rotation the parent does not have
    ...
verdict: Pca21 is a distortion of Pbcm: Pbcm can be the parent (a group-subgroup relation); run `compare Pbcm Pca21` for the modes.
```

Each direction (A as the parent of B, B as the parent of A) is tried with progressively looser strain and displacement
limits. The test that decides is **exact and operation by operation**: the child is laid on the parent's own lattice (strain
and rotation removed), its symmetry operations are found there, and each must be one of the parent's operations (same
rotation, same translation modulo the lattice). A comparison of point groups cannot tell Pbcm from Pbca (both mmm); this can.

Operations the parent lacks are listed with a kind:

`rotation`
: the child has symmetry the parent does not: the real parent has more symmetry, or the two structures are siblings.

`translation`
: the right rotation but a different glide, screw or origin.

`compare` runs the same check and raises the `not-subgroup-ops` error. Among overlays of similar quality it uses the
tightest one that *respects the parent's symmetry*, not merely the lowest rms.

## 2. Not nested, but both distort the same higher-symmetry structure

Two polymorphs are often distortions of a third structure: a perovskite with an R-point tilt and another with a polar
zone-centre mode, or hafnia's Pca2₁ and Pbca, both from fluorite. `--common` looks for that **common parent** in two ways
and keeps a candidate only if **both** structures are subgroup-distortions of it (the exact check above):

- **Pseudo-symmetry search.** The largest *group* of operations each structure obeys approximately, at tolerances of 0.05 to
  0.5 Å. It is built so that every product of operations is re-checked against the atoms, so a loose tolerance gives the
  largest consistent group, not a heap of unrelated operations. The structure is then idealised with it and reduced to its
  primitive cell. `--max-tol` extends the range and `--species-tol O=3` lets the anions move more.
- **`--parent FILE`** (repeatable): your own candidate, such as the aristotype of the family.

Among the valid candidates it uses the highest-symmetry one that needs about the smallest displacement (`--pick N` takes
another from the list). Both structures are then decomposed against it with the same irrep convention, and the modes are
tabulated side by side:

```text
parent used: Pm-3m (#221), 5 atoms per primitive cell (pseudo-symmetry of tilt at 0.3 A)
  wavevector      irrep          dim            tilt           polar   present in
  (1/2,1/2,1/2)   R4+              3          0.3536          0.0000   only tilt
  (0,0,0)         GM4-             3          0.0000          0.0746   only polar
```

The tilt (R4⁺) and the polar mode (GM4⁻) are separate distortions of the same cubic perovskite. For the hafnia pair against
fluorite the table shows that Pca2₁ is X2⁻ + X5⁺ + GM4⁻ (+ X5⁻, X3⁻), and that Pbca shares X5⁺ but has large modes at
(0,¼,0) and W that Pca2₁ lacks. The real output is in `examples/hfo2/relations/`.

:::{note}
The same irrep present in both structures can still point in different directions (different domains or isotropy
subgroups), and the `+`/`-` and numbering of labels depend on the origin of the parent that was chosen.
:::

## 3. Nothing small connects them

The pseudo-symmetry search finds parents reachable by displacements of up to about **half an interatomic distance**. If
the two structures are further from any common parent, the search finds nothing (or, with a loose `--species-tol`, a wrong
group) and the output tells you to pass `--parent`. The hafnia phases are 0.5-1.2 Å from fluorite, too far for the search,
which is why the example above is run with `--parent`.

`relate` can also show that a suspected parent is *not* one. Pbcm is not a subgroup of fluorite: some of its operations
differ from fluorite's by a translation of 0.85 Å. Pbcm and fluorite are both parents of Pca2₁, but neither is nested in
the other.

**Reconstructive transitions**, where no common parent exists at small displacement, are outside this tool.

## Options

| Option | Meaning |
|---|---|
| `--common` | search for a common parent (pseudo-symmetry) and compare both structures against it |
| `--parent FILE` | a candidate common parent; implies `--common`; repeatable |
| `--max-tol` | largest tolerance of the pseudo-symmetry search, in Å (default 0.5) |
| `--species-tol O=3` | per-species tolerance multipliers (anions often move more). Loose tolerances can invent symmetry, so use with care |
| `--no-search` | use only the `--parent` files |
| `--no-modes` | find the common parent but skip the mode decomposition (fast) |
| `--pick N` | use the N-th valid common parent instead of the closest one |
| `--tol`, `--sym-tol` | symmetry tolerances for the two structures |

## From Python

```python
from distortkit import read_structure
from distortkit.relate import relate

a, b = read_structure("Pca21.cif"), read_structure("Pbca.cif")
fluorite = read_structure("fluorite_Fm-3m.cif")
rel = relate(a, b, names=("Pca21", "Pbca"), common=True, parents=[("fluorite", fluorite)], search=False)
print(rel.verdict)                      # "siblings"
print(rel.common.chosen.parent.sg_text) # Fm-3m (#225)
for row in rel.common.rows:             # the side-by-side mode table
    print(row.label, row.amp_a, row.amp_b, row.where)
```

See {py:func}`distortkit.relate.relate` and {py:class}`distortkit.relate.Relation`.
