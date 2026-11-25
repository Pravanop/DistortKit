# DistortKit

**Symmetry-mode analysis of crystal distortions, from the command line or from Python.**

Give DistortKit a high-symmetry *parent* structure and a lower-symmetry *child*. It aligns them by itself, then tells you
which symmetry-adapted modes (irreps) make up the distortion, how large each one is, what symmetry each one leads to, how
the cell is strained, and what the whole thing means for the phase transition. Nothing needs to be aligned by hand:
the child may be in any setting, orientation or atom order.

```{image} _static/gallery/polar_mode.gif
:alt: The polar GM2- mode of hafnia oscillating about the parent positions
:class: gallery
:width: 360px
:align: center
```

::::{grid} 1 2 2 2
:gutter: 3

:::{grid-item-card} Get started
:link: installation
:link-type: doc

One `pip install` gives every feature. Then try the ten-minute [quickstart](quickstart.md).
:::

:::{grid-item-card} Guides
:link: guide/index
:link-type: doc

Task by task: analyse a distortion, build structures along it, draw arrows and animations, relate structures that are
not group-subgroup related, and read Landau couplings.
:::

:::{grid-item-card} Concepts
:link: concepts/index
:link-type: doc

How the method works, the conventions behind the numbers, how to interpret every line of a report, and what every
diagnostic means.
:::

:::{grid-item-card} Reference
:link: reference/index
:link-type: doc

Every command-line option, the full Python API, and the data tables.
:::
::::

## What it does

| You have | DistortKit gives you | Command |
|---|---|---|
| a parent and a child structure | the displacement **modes** with irrep labels and amplitudes, the child space group each leads to, the strain, the displacement of every Wyckoff site and atom | `compare` |
| an analysis you want to explore | structures with chosen modes or atoms frozen in (POSCAR/CIF), VESTA arrows (mCIF), animated GIFs | `show`, `freeze` |
| two structures that are *not* group-subgroup related | the reason why, and a **common parent** that both are distortions of, with their modes side by side | `relate` |
| an analysis | how much of the distortion each symmetry **explains**, and which modes **drive** which | `explain` |
| the modes of an analysis | the allowed **Landau terms** and mode-mode couplings | `invariants` |
| a phonopy `band.yaml` | the irrep of every phonon and the **symmetry it leads to** when frozen in | `phonons` |
| a POSCAR with no symmetry information | automatic symmetry assignment, then all of the above | `check`, `symmetrize` |

```bash
pip install git+https://github.com/Pravanop/DistortKit.git

distortkit compare parent.vasp child.vasp        # modes, strain, sites, diagnostics
distortkit freeze  child_analysis.json --modes GM2- --amplitude 1.0 -n 5
```

```python
from distortkit import analyze

res = analyze("parent.vasp", "child.vasp")
print(res.report())
for mode in res.comparison.modes:
    print(mode.id, mode.amplitude)
```

The [phonon viewer](https://pravanop.github.io/DistortKit/) is a companion web app: open a phonopy `band.yaml`, pick a
mode on the band structure and watch the atoms move. It runs entirely in your browser.

:::{note}
DistortKit is an independent, open-source implementation and is not affiliated with the ISOTROPY Software Suite
(Brigham Young University). Only the *names* of irreps (X5+, R4+ ...) come from two ISOTROPY data files, which are
bundled with attribution and are optional. See [Citing and licence](citing.md).
:::

```{toctree}
:hidden:
:caption: Start here

installation
quickstart
```

```{toctree}
:hidden:
:caption: Guides

guide/index
```

```{toctree}
:hidden:
:caption: Understanding the results

concepts/index
```

```{toctree}
:hidden:
:caption: Reference

reference/index
```

```{toctree}
:hidden:
:caption: Project

development
changelog
citing
```
