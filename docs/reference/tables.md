# Data tables

DistortKit ships four tables in `distortkit/tables/`.

| File | What | Where it comes from |
|---|---|---|
| `space_groups.json` | the 230 space groups, International Tables default settings | spglib's database (BSD-3), via `tools/build_tables.py` |
| `wyckoff.json` | all 1731 Wyckoff positions with their letters | computed from the group operations by `tools/build_tables.py`; letters from spglib |
| `data_isotropy.txt`, `data_irreps.txt` | irrep labels (X5+, R4+ ...) | ISOTROPY Software Suite (Stokes, Hatch, Campbell, BYU); unmodified; **please cite it** |

The first two are open data that the repository can regenerate. The last two are bundled with attribution (see
[Citing and licence](../citing.md)) and are **optional**: without them everything works except the label names.

## Space groups

`space_groups.json` holds the operations of each of the 230 groups in the conventional cell (centring included), plus the
short and full Hermann-Mauguin symbols, the Schoenflies symbol and the point group. Settings follow the International Tables
default: **origin choice 2** for the 24 groups that have two origins, hexagonal axes for rhombohedral groups, and unique axis b
for monoclinic groups.

## Wyckoff positions

`wyckoff.json` lists, per group, every Wyckoff position as a template `const + x*row0 + y*row1 + z*row2` with its multiplicity.
They are *computed*, not copied: for every point of a fine grid the site-symmetry group is found; the fixed subspace of that group
through the point is a special position (a point, line or plane); subspaces equivalent under the group are one Wyckoff
position. The International Tables **letter** of each position is read from spglib on a test structure with an atom at a generic
point of it (decorated with a second species on a general position so that the structure has exactly the symmetry of the group).

## How the tables are checked

`tools/verify_tables.py /path/to/iso` compares both JSON tables with ISOTROPY's `data_space.txt` and `data_wyckoff.txt` (not
distributed here):

- all **230 operation sets** are identical;
- all **1731 Wyckoff positions** are the same special positions, once ISOTROPY's different conventions are converted. ISOTROPY
  writes the templates of centred groups in the primitive cell and, for monoclinic groups, with another unique axis, and some
  groups use another origin; 105 of the 230 groups need such a conversion.

The test suite checks the tables independently of ISOTROPY: that every group is a group (identity, closure), multiplicities and
letters per group, known groups (Pm-3m has 14 positions, Fm-3m 12, Pnma 4, P-1 9), the total of 1731, and agreement with spglib
(skipped if spglib is not installed).

## Rebuilding the tables

```bash
pip install spglib
python tools/build_tables.py        # rewrites distortkit/tables/space_groups.json and wyckoff.json (about 40 s)
python tools/verify_tables.py /path/to/iso    # optional: compare with a copy of the ISOTROPY tables
```

## Wyckoff letters are conventional for some groups

For groups with a large normaliser, the letters a structure's special positions get depend on the choice of origin and basis. P2 is
the extreme case: its four 2-fold axes (0|½, y, 0|½) are all equivalent under the normaliser, which contains translations and
shears of the a-c plane, so which one is called `1a` is a convention. DistortKit follows spglib and the International Tables.

## The irrep label tables

`data_isotropy.txt` and `data_irreps.txt` are plain text: a line holding an array name, followed by whitespace-separated integers
or double-quoted strings. They give, for every parent space group, the irrep labels and the isotropy subgroups (child space-group
numbers) with their number of free parameters. To use another copy, set `ISODATA=/path/to/folder` or call
`distortkit.isodata.set_data_dir(path)`. See [Irrep labels](../concepts/labels.md).
