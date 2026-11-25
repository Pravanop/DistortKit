# Irrep labels

(irrep-labels)=

An irrep is named by the standard labels of the Miller-Love tables: R4+, GM4-, X5+ and so on. The names come from two ISOTROPY
data files (see [Data tables](../reference/tables.md)). Everything else in DistortKit is computed from scratch, and works
without them: modes are then called `irrep5`.

## How a label is decided

The ISOTROPY tables give, for every parent space group and irrep label, the isotropy subgroups (the child space-group numbers)
and their number of free parameters. For each irrep found here the same **fingerprint** is computed (each isotropy subgroup is
identified with `spacegroup.identify`) and looked up. When the irrep has inversion parity at the standard origin, parity
separates labels that otherwise share a fingerprint (R4+ against R5-).

- A label is reported only if its fingerprint matches. If two or more labels match, **all are listed** (`M2+/M3+`) and an
  `ambiguous-label` note is added. Nothing is guessed.
- In the cubic perovskite this gives R4+ (tilts), R4-, R5+, R1+, R3+ at R; X1+, X3-, X4-, X5+, X5- at X; GM4-, GM5- at Γ; and
  M5+, M5- at M. At M a few same-parity irreps stay ambiguous (M2+/M3+, M1+/M4+).
- An irrep whose fingerprint is in no table is reported without a label, and a `no-label` note is added. Labels exist only
  for irreps whose isotropy fingerprint appears in the tables (special k-points and lines).

## The `+`/`-` depends on the origin

Labels refer to the standard origin of the parent group, as in ISOTROPY. The origin used is the equivalent standard origin
*nearest to your coordinates*, and the report prints where it is and which atom sits there:

```text
irrep labels: standard origin of Pbcm at parent coordinates (-0.000, -0.000, -0.000); the +/- in a label depends on this origin choice
```

Putting the A site at the origin instead of the B site swaps R4+ for R5- in the perovskite; a test checks exactly this. **Use the
origin you intend.** If you compare analyses of different structures, make sure both use the same origin convention (the
side-by-side table of `relate` uses the origin of the common parent it picked).

## Without the label tables

If the two ISOTROPY files cannot be found, every mode is named `irrep<N>` and the child space groups are still found (they need
only the open tables). To use your own copy, set `ISODATA=/path/to/folder`.
