# Animations

`show --gif` writes an animated GIF of the atoms moving in a mode (or any selection), using the same selections as
[`freeze`](freeze.md) and the [arrow files](arrows.md).

```{image} ../_static/gallery/polar_mode.gif
:alt: The polar mode of hafnia at full amplitude
:class: gallery
:width: 360px
:align: center
```

The atoms oscillate about their **parent** positions: 0 → +max → 0 → −max → 0. **max is a fraction or percentage of the
amplitude found in the child**: 100 % is the child's own distortion, 50 % is half of it. The picture shows element-coloured
atoms, bonds (half-bonds leave the cell), the supercell outline, and a caption with the selection and the current percentage.

```bash
distortkit show an.json --gif --modes GM2- --fraction 100%        # the polar mode at full amplitude
distortkit show an.json --gif --modes GM2-,GM1+ --fraction 50%    # coupled modes, half amplitude
distortkit show an.json --gif --part 'GM2-:Hf' --fraction 1       # certain atoms within a mode
distortkit show an.json --gif --each mode --fraction 75% --view b --arrows
distortkit show an.json --gif --modes GM2- --amplitude 0.4        # largest excursion in Angstrom instead
```

## Options

| Option | Meaning |
|---|---|
| `--fraction 50%` or `0.5` | the largest displacement as a fraction of the amplitude found in the child (asked for at a terminal if omitted) |
| `--amplitude A` | the largest displacement in Å instead |
| `--frames N` | frames per cycle (default 24) |
| `--fps` | frames per second |
| `--oneway` | parent → max → parent, with no negative half |
| `--view iso\|a\|b\|c\|-a\|-b\|-c` | the viewing direction; or set `--elev` and `--azim` yourself |
| `--arrows` | also draw the displacement arrows |
| `--no-bonds` | do not draw bonds |
| `--size` | image size in pixels |
| `--loops` | times the GIF repeats (0 = forever) |
| `--outdir`, `--prefix` | where to write (default `animations/` next to the analysis file) and a file-name prefix |

An `animations_manifest.txt` lists the files.

:::{tip}
Look **down an axis perpendicular to the atomic motion**: `--view b` for motion along c shows it best. A view along the
motion hides it.
:::

```{image} ../_static/gallery/polar_mode_arrows.gif
:alt: The polar mode at half amplitude, viewed along b, with arrows
:class: gallery
:width: 360px
:align: center
```

*The polar mode at half amplitude, seen along b with `--arrows`.*

## Requirements

Rendering uses matplotlib and Pillow, which are installed with DistortKit. They can also live in a separate environment
(set `DISTORTKIT_PYTHON`, see [Installation](../installation.md)). If two neighbouring frames are pixel-identical, the GIF
writer merges them into one longer frame: with 6 frames you may get 4 stored frames, with the same timing.
