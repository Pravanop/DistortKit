# Arrows in VESTA

`show --mcif` writes **mCIF files that carry the atomic displacements as vectors**. Open one in VESTA and every atom has
an arrow showing how it moves in that mode.

:::{note}
mCIF is only the *carrier*: VESTA draws "magnetic moments" as arrows, so a displacement stored as a moment is drawn as an
arrow. Nothing magnetic is implied.
:::

The atoms sit at the **parent** positions in the child's supercell, so a mode at k ≠ 0 shows its whole modulation. Atoms
with no displacement in the selection get no arrow.

```bash
distortkit show an.json --mcif                                      # one file per mode
distortkit show an.json --mcif --modes GM2-                         # a single mode
distortkit show an.json --mcif --modes GM2-,GM1+                    # coupled modes (their sum, as in the child)
distortkit show an.json --mcif --part 'GM2-:Hf'                     # certain atoms within a mode
distortkit show an.json --mcif --part 'GM2-:Hf' --part 'GM1+:O*0.5'
distortkit show an.json --mcif --modes GM2- --amplitude 0.5         # rescale the amplitude (negative reverses)
distortkit show an.json --mcif --each site                          # sets, as in `freeze`; also --pairs, --cumulative
```

The selections use the same words as [`freeze`](freeze.md). Files go to `arrows/` next to the analysis file (`--outdir`),
together with an `arrows_manifest.txt` listing each file, its selection, amplitude, arrow count and longest arrow.

## In VESTA

1. **File → Open** the `.mcif`.
2. Under **Properties → Vectors**, set the arrow length and colour. Vectors are stored in Å (`--arrow-scale N` multiplies
   them), so a tiny mode may need a large scale in VESTA.

## Details

The vectors are stored as components along the unit vectors of the supercell axes (`_atom_site_moment.crystalaxis_x/y/z`).
That is exact for non-orthogonal cells too, which is tested with a hexagonal cell. Examples for the hafnia pathway are in
`examples/hfo2/arrows/`.
