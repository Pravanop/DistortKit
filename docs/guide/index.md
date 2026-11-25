# Guides

Each guide covers one task from start to finish. They all work from the same two ingredients: a **parent** and a
**child** structure, or the **analysis file** that [`compare`](analyze.md) writes.

```{toctree}
:maxdepth: 1

analyze
freeze
arrows
animations
relate
explain
invariants
phonons
viewer
python
```

| I want to... | Read |
|---|---|
| find the modes of a distortion, with amplitudes and labels | [Analysing a distortion](analyze.md) |
| write POSCAR/CIF files with chosen modes or atoms frozen in | [Building structures along a distortion](freeze.md) |
| see a mode as arrows in VESTA | [Arrows in VESTA](arrows.md) |
| make an animated GIF of a mode | [Animations](animations.md) |
| understand why two structures are not group-subgroup related, and find their common parent | [Structures that are not nested](relate.md) |
| know which symmetry explains how much, and which mode drives which | [Which mode drives which](explain.md) |
| list the allowed Landau terms and couplings | [Landau invariants](invariants.md) |
| find the irrep and resulting symmetry of every phonon | [Symmetry of phonons](phonons.md) |
| look at phonon modes in a browser | [Phonon viewer](viewer.md) |
| call all of this from my own scripts | [Use it from Python](python.md) |
