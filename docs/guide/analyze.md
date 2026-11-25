# Analysing a distortion

`distortkit compare PARENT CHILD` decomposes the difference between two structures into symmetry-adapted modes. This
is the central command: every other command either feeds it or reads what it writes.

```bash
distortkit compare parent.vasp child.vasp
```

## What you provide

A **parent** with higher symmetry and a **child** that is a distortion of it. DistortKit finds the alignment itself, so
none of these need to match:

- the **setting and orientation** of the cell (the child may be rotated, or described in a supercell or a different
  choice of axes),
- the **origin** (the child may be shifted by any vector),
- the **order of the atoms**.

What does have to hold:

- the child is an **integer supercell** of the parent's primitive cell (a 2×2×2 cell, a √2×√2 cell, the 4-cell
  I4/mcm cell of a perovskite, and so on),
- it has the **same atoms**: no vacancies, substitutions or partial occupancy,
- it is close enough to the parent: by default up to 12 % strain and 1 Å atomic displacement (`--strain-tol`, `--match-tol`).

If these fail, [`relate`](relate.md) tells you why and whether another parent would work.

## Input files

(input-files)=

DistortKit reads three formats, chosen by extension or content:

| Format | Notes |
|---|---|
| **POSCAR / CONTCAR** | VASP 5 format with element names, direct or Cartesian coordinates. |
| **CIF** | Must list its **symmetry operations** (`_symmetry_equiv_pos_as_xyz` or `_space_group_symop_operation_xyz`). A CIF with only a space-group symbol is rejected, because the symbol alone does not fix the setting and origin. A CIF written by FINDSYM (as in `examples/hfo2/`) qualifies; for any other, `distortkit symmetrize` can write one with explicit operations. |
| **JSON** | `{"parameters": [a, b, c, alpha, beta, gamma], "atoms": [["Sr", 0.5, 0.5, 0.5], ...]}` or `"lattice"` (3×3, rows are vectors) instead of `"parameters"`. See `examples/srtio3_cubic.json`. |

### A parent without symmetry information

A POSCAR carries only a cell and atoms. If the parent file has no symmetry operations, `compare` assigns them for you:
it runs pymatgen's `SpacegroupAnalyzer` at several tolerances, picks the one with the highest symmetry up to 0.1 Å,
averages the positions over the operations *in your own setting and origin*, and saves the idealised parent as
`<name>_symmetrized.cif` next to it.

You can do the two steps yourself. `check` tells you how symmetric the structure really is, and `symmetrize` writes the CIF:

```bash
distortkit check noisy_parent.vasp
```

```text
space group vs tolerance (A): 0.0001: P1 (#1), 0.001: P1 (#1), 0.01: Cm (#8), 0.05: Pm-3m (#221), 0.1: Pm-3m (#221), 0.3: Pm-3m (#221)
[INFO   ] no-symmetry-info: noisy_parent.vasp: no explicit symmetry operations in the file; symmetry is detected from the structure
[INFO   ] parent-ops: parent has 1 symmetry operations per primitive cell at tolerance 0.001 A
[WARNING] parent-p1: parent has no symmetry at this tolerance (space group P1): it is probably not the high-symmetry reference; increase the tolerance or symmetrise it
[WARNING] parent-tolerance: parent gains symmetry at larger tolerance (43 operations at 0.01 A instead of 1): its coordinates may be slightly off-symmetry; consider `symmetrize` or a larger --tol
```

```bash
distortkit symmetrize noisy_parent.vasp --out parent_sym.cif
```

```text
Pm-3m (#221), point group m-3m  [pymatgen]
space group vs tolerance: 0.0001: P1 (#1), 0.001: P1 (#1), 0.01: Cm (#8), 0.05: Pm-3m (#221), 0.1: Pm-3m (#221), 0.3: Pm-3m (#221)
note: symprec chosen automatically: 0.05 A (highest symmetry up to 0.1 A)
wrote parent_sym.cif
```

This parent is a perovskite with coordinates noisy at the 10⁻³ Å level (typical of a relaxed structure). Its table shows
the symmetry rising from P1 to Pm-3m as the tolerance grows, so 0.05 Å is chosen. Use `--symmetrize off` to switch the
automatic step off, `--symprec` to set the precision yourself, and `--symmetrize builtin` to avoid pymatgen.

:::{tip}
By default the symmetry is assigned **in your own setting and origin**. The origin matters: the `+`/`-` of irrep labels
depends on it. See [Irrep labels](../concepts/labels.md).
:::

## Reading the report

The report has seven blocks. [Interpreting results](../concepts/interpreting.md) explains each line in detail; in short:

1. **Header**: sizes, the supercell matrix relating the child to the parent's primitive cell, the origin shift, the
   origin used for irrep labels, and the atom matching (rms and maximum displacement).
2. **Child symmetry**: the child's space group and the exact check that every one of its operations is also an operation of
   the parent (`every operation of the child is an operation of the parent (4 of 8; index 2)`).
3. **Strain**: the symmetric strain in the parent's Cartesian axes after removing the rigid rotation, and its split into
   strain irreps.
4. **Displacement modes**: one entry per irrep, with wavevector, label, dimension, the species that move, the amplitude, and
   the isotropy subgroup (child space group) its direction fits.
5. **Wyckoff sites**: the displacement of each Wyckoff site of the parent and how much each mode contributes.
6. **Per-atom table** (`--atoms`): each atom's displacement and each mode's share.
7. **Totals and checks**: total displacement, anything unexplained, and warnings.

Amplitudes are root-sum-square displacements in Å over the whole child supercell, so squared amplitudes of all modes add up
to the squared total displacement. Use `--min-amp` (default 0.001 Å) to hide small modes.

## Options

| Option | Default | Effect |
|---|---|---|
| `--tol` | 0.001 Å | symmetry tolerance for the parent |
| `--sym-tol` | 0.02 Å | symmetry tolerance for the child (set it higher for a relaxed, slightly noisy child) |
| `--strain-tol` | 0.12 | largest lattice strain allowed when relating the cells |
| `--match-tol` | 1.0 Å | largest atomic displacement allowed when pairing atoms |
| `--min-amp` | 0.001 Å | hide modes smaller than this |
| `--atoms` | off | also print the per-atom table |
| `--symmetrize` | `auto` | how to symmetrise a parent without symmetry (`auto`, `pymatgen`, `builtin`, `off`) |
| `--symprec` | `auto` | precision for that step |
| `--no-labels` | off | skip irrep names and child space groups (faster) |
| `--fast` | off | skip the order-parameter fits for big stars |
| `--save` / `--no-save` | saves | where to write the analysis file |
| `--json` | off | print everything as JSON |
| `--verbose` | off | also show informational checks |
| `--strict` | off | exit with status 2 on any warning |

Exit status: 0 on success, 1 if an error was raised (see [Diagnostics](../concepts/diagnostics.md)), 2 for a warning with `--strict`.

## The analysis file

Unless you pass `--no-save`, `compare` writes `<child>_analysis.json` next to the child. It holds everything needed to
rebuild structures later: every mode's displacement of every atom, the Wyckoff sites, atom labels and the strain. The
commands [`show`](freeze.md), [`freeze`](freeze.md), [`explain`](explain.md) and [`invariants`](invariants.md) all read it, which
is why you choose what to freeze *after* reading the report.

## When it does not work

- **"no integer supercell of the parent matches the child lattice"**: the child is not a supercell of this parent, or is
  strained by more than `--strain-tol`. Run `distortkit relate` for a diagnosis.
- **A `not-subgroup-ops` error**: the child has symmetry operations the parent lacks, so this is not a valid parent for it.
  The real parent has more symmetry, or the structures are siblings. Run `distortkit relate` (see [Structures that are not nested](relate.md)).
- **A parent that is P1**: the coordinates are noisy. Symmetrise it or raise `--tol`.
- **Slow**: modes with large supercells are slow (see [Limits](../concepts/limits.md)); `--fast` and `--no-labels` help.
