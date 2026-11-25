# Diagnostics

DistortKit checks its input and its own results and reports **findings**. Each has a *level*, a stable *code* and a message:

`error`
: The analysis cannot run or cannot be trusted. The command exits with status 1.

`warning`
: Look at this. With `--strict` the command exits with status 2.

`info`
: Context. Shown with `--verbose`, except `ambiguous-label` and `no-label`, which always appear.

In Python they are {py:class}`distortkit.checks.Finding` objects on `res.findings` and `res.comparison.findings`.

## Input checks

| Level | Code | Meaning and what to do |
|---|---|---|
| error | `file-missing` | the file does not exist |
| error | `file-empty` | the file is empty |
| info | `file-format` | the format was guessed from the content and treated as a POSCAR |
| info | `no-symmetry-info` | the file lists no symmetry operations; symmetry is detected from the structure (a parent is symmetrised automatically) |
| error | `no-atoms` | the structure has no atoms |
| warning | `species-name` | a species is not a chemical element symbol (labels like `Hf1` are fine; check typos) |
| error | `singular-cell` | the lattice vectors are linearly dependent |
| info | `left-handed` | the lattice is left-handed and is flipped internally |
| warning | `short-cell` | a cell vector is shorter than 1.5 Å: probably a unit mistake |
| info | `skewed-cell` | very skewed cell angles (below 30° or above 150°); the cell is reduced internally |
| info | `wrapped` | fractional coordinates outside [0, 1) are wrapped |
| error | `overlap` | two atoms are closer than 0.3 Å: duplicate atoms? |
| warning | `close-atoms` | the closest atoms are closer than 0.9 Å |
| warning | `file-note` | a note from reading the file, for example that a CIF has partial occupancies, which are ignored (all sites are treated as fully occupied) |

## Parent checks

| Level | Code | Meaning and what to do |
|---|---|---|
| info | `parent-ops` | the number of symmetry operations of the parent at the tolerance in use |
| warning | `parent-p1` | the parent has no symmetry at this tolerance: it is probably not the high-symmetry reference. Increase `--tol` or run `symmetrize` |
| warning | `parent-tolerance` | the parent gains symmetry at a larger tolerance: its coordinates are slightly off-symmetry. Consider `symmetrize` or a larger `--tol` |
| info | `symmetrized` | the parent file had no symmetry information; it was symmetrised and the idealised CIF written |

## Pair checks

| Level | Code | Meaning and what to do |
|---|---|---|
| error | `atom-count` | the child's atom count is not an integer multiple of the parent's primitive cell: not an integer supercell |
| error | `composition` | the compositions differ (vacancies and substitutions are not supported) |
| warning | `volume` | the child's volume does not match the number of parent cells its atoms would fill |

When the pair does not line up at all, the error text ends with a hint to run `distortkit relate`.

## Result checks

| Level | Code | Meaning and what to do |
|---|---|---|
| warning | `large-displacement` | the rms atomic displacement is above 0.4 Å: the match may be wrong, or the structures are not related by a small distortion |
| warning | `max-displacement` | the largest displacement is above 0.8 Å: check the atom matching |
| warning | `large-strain` | the strain magnitude is above 6 %: the linearised analysis loses accuracy |
| warning | `forbidden-strain` | part of the strain is not allowed by the child's own symmetry: noise or a wrong alignment |
| error | `not-subgroup` | the child's point group is not a subgroup of the parent's: not a valid parent |
| error | `not-subgroup-ops` | some of the child's symmetry operations are not operations of the parent (the rotation part differs). The real parent probably has more symmetry, or the structures are siblings: run `relate` |
| warning | `origin-mismatch` | the child's operations differ from the parent's only by a translation: a different origin or setting, or a glide or screw the parent lacks |
| info | `alignment` | the tightest overlay did not respect the parent's symmetry; a looser one that does was used |
| warning | `neglected-modes` | more than 5 % of the displacement is in stars below the threshold and was not decomposed: lower `min_star_amp` |
| warning | `unexplained` | displacement is not explained by the decomposed modes |
| info | `no-distortion` | the child is identical to the parent within tolerance |
| info | `same-space-group` | child and parent have the same space group |
| info | `ambiguous-label` | two or more irrep labels have identical fingerprints; all are listed and none is guessed |
| info | `no-label` | the irrep matches no tabulated label |

## Related errors from the analysis

Some conditions raise an error message directly, with the reason:

- **"no integer supercell of the parent matches the child lattice"**: the lattices cannot be related by an integer matrix within
  `--strain-tol`.
- **"could not match the child atoms onto any parent supercell within match_tol"**: the cell fits but the atoms cannot be
  paired within `--match-tol` (1 Å by default).
- **Space-group identification stops** when an operation set is not a group, for an off-symmetry structure. Raise the tolerance
  or symmetrise first.

See also [Interpreting results](interpreting.md).
