<h1 align="center">DistortKit</h1>

<p align="center"><b>Symmetry-mode analysis of crystal distortions, from the command line or from Python.</b></p>

<p align="center">
  <a href="https://github.com/Pravanop/DistortKit/actions/workflows/tests.yml"><img alt="tests" src="https://github.com/Pravanop/DistortKit/actions/workflows/tests.yml/badge.svg"></a>
  <a href="https://pravanop.github.io/DistortKit/docs/"><img alt="documentation" src="https://img.shields.io/badge/docs-read%20the%20docs-1f6f78"></a>
  <a href="LICENSE"><img alt="MIT licence" src="https://img.shields.io/badge/licence-MIT-blue"></a>
  <img alt="Python 3.9+" src="https://img.shields.io/badge/python-3.9%2B-blue">
</p>

<p align="center">
  <img src="examples/hfo2/animations/polar_01_GM2-.gif" alt="The polar GM2- mode of hafnia oscillating about the parent positions" width="320"><br>
  <sub>The polar mode that takes hafnia from Pbcm to Pca2<sub>1</sub>, drawn by <code>distortkit show --gif</code>.</sub>
</p>

An open-source Python toolkit for analyzing crystal distortions, in the spirit of existing symmetry-mode analysis packages
(DistortKit is an independent endeavour, not affiliated to any previous efforts). Give it a high-symmetry **parent** and a
lower-symmetry **child**. It aligns them by itself, then tells you which symmetry-adapted modes make up the distortion, how
large each is, what symmetry each one leads to, how the cell is strained, and what it all means for the phase transition.
The child can be in any setting, orientation or atom order.

| You have | You get | Command |
|---|---|---|
| a parent and a child structure | modes with irrep labels and amplitudes, the child space group each leads to, strain, displacement per Wyckoff site and atom | `compare` |
| an analysis to explore | structures with chosen modes or atoms frozen in (POSCAR/CIF), VESTA arrows, animated GIFs | `show`, `freeze` |
| two structures that are *not* group-subgroup related | the reason why, and a **common parent** with both sets of modes side by side | `relate` |
| an analysis | how much of the distortion each symmetry **explains**, and which modes **drive** which | `explain` |
| the modes of an analysis | the allowed **Landau terms** and mode-mode couplings | `invariants` |
| a phonopy `band.yaml` | the irrep of every phonon and the **symmetry it leads to** | `phonons` |
| a POSCAR with no symmetry information | automatic symmetry assignment, then all of the above | `check`, `symmetrize` |

## Install

```bash
pip install git+https://github.com/Pravanop/DistortKit.git
distortkit --help
```

One command installs everything (numpy for the analysis, pymatgen for symmetry assignment, matplotlib and Pillow for GIFs).
Python 3.9 or newer. Details and troubleshooting: [Installation](https://pravanop.github.io/DistortKit/docs/installation.html).

## Try it

The `examples/` folder has the ferroelectric distortion of hafnia, from the centrosymmetric Pbcm parent to the polar Pca2<sub>1</sub> child:

```bash
git clone https://github.com/Pravanop/DistortKit && cd DistortKit
distortkit compare examples/hfo2/Pbcm.cif examples/hfo2/Pca21.cif
```

```text
child symmetry: space group Pca2_1 (#29), point group mm2 (4 operations modulo lattice translations); subgroup of the parent point group
  every operation of the child is an operation of the parent (4 of 8; index 2)

displacement modes (amplitude = root-sum-square over the 1-cell supercell, A):
  [m1] k=(0,0,0) star of 1, GM2- irrep 8 (dim 1, real) on Hf/O: 1.1844
      direction fits isotropy subgroup mm2 (a) -> Pca2_1 (#29) (residual 8.9e-16)
  [m2] k=(0,0,0) star of 1, GM1+ irrep 4 (dim 1, real) on Hf/O: 0.3815
      direction fits isotropy subgroup mmm (a) -> Pbcm (#57) (residual 3.1e-15)
```

The distortion is two modes: the polar `GM2-` (1.18 Å), which alone takes Pbcm to Pca2<sub>1</sub>, and the fully symmetric
`GM1+`. (An excerpt; the report also has strain, per-site and per-atom displacements, and diagnostics.) From there:

```bash
distortkit freeze  examples/hfo2/Pca21_analysis.json --modes GM2- --amplitude 0.8 -n 3   # structures along the mode
distortkit explain examples/hfo2/fluorite_to_Pca21_analysis.json                         # which mode drives which
```

## From Python

Every command is a function call:

```python
from distortkit import analyze

res = analyze("examples/hfo2/Pbcm.cif", "examples/hfo2/Pca21.cif")
print(res.comparison.parent_sg.label(), "->", res.comparison.child_sg.label())   # Pbcm (#57) -> Pca2_1 (#29)
for mode in res.comparison.modes:
    print(mode.id, mode.label.text, f"{mode.amplitude:.4f} A")                    # m1 GM2- 1.1844 A
```

## Documentation

**<https://pravanop.github.io/DistortKit/docs/>**

| | |
|---|---|
| [Quickstart](https://pravanop.github.io/DistortKit/docs/quickstart.html) | ten minutes on a real example |
| [Guides](https://pravanop.github.io/DistortKit/docs/guide/index.html) | analysing a distortion, building structures, VESTA arrows, animations, `relate`, `explain`, `invariants`, phonons, Python |
| [Concepts](https://pravanop.github.io/DistortKit/docs/concepts/index.html) | how it works, conventions, irrep labels, **interpreting every line of a report**, diagnostics, limits |
| [Reference](https://pravanop.github.io/DistortKit/docs/reference/index.html) | every command-line option, the Python API, the data tables |

## Phonon viewer

[`viewer/`](viewer/README.md) is a companion web app: open a phonopy `band.yaml`, pick a mode on the band structure, and watch the
atoms move. It runs entirely in your browser and is published at <https://pravanop.github.io/DistortKit/>.

## Good to know

- The child must be an **integer supercell** of the parent's primitive cell with the **same atoms** (no vacancies or substitutions).
- Irrep **labels** (X5+, R4+ ...) come from two ISOTROPY data files bundled with attribution. They are optional: without them modes are
  called `irrep5`. The space-group and Wyckoff tables are open data generated by `tools/build_tables.py` and verified against
  ISOTROPY's for all 230 groups.
- The `+`/`-` of a label depends on the origin of the parent: [Irrep labels](https://pravanop.github.io/DistortKit/docs/concepts/labels.html).
- Symmetry says what is **allowed**, not how large a coupling is or which mode goes soft. See [Limits](https://pravanop.github.io/DistortKit/docs/concepts/limits.html).

## Development

```bash
pip install -e ".[docs]"
python -m unittest discover -s tests                  # about 2.5 minutes
sphinx-build -W -b html docs docs/_build/html         # the documentation
```

Bug reports and questions are welcome in [Issues](https://github.com/Pravanop/DistortKit/issues); a command, its two input files and the
full output are usually enough to reproduce a problem. See [Development](https://pravanop.github.io/DistortKit/docs/development.html).

## Licence, citation, acknowledgements

The code is MIT-licensed ([LICENSE](LICENSE)). The two ISOTROPY label tables keep their own terms: the ISOTROPY manual allows
distribution provided publications using the suite acknowledge it, see [NOTICE](NOTICE). If you publish results that use the irrep
labels, please cite *H. T. Stokes, D. M. Hatch and B. J. Campbell, ISOTROPY Software Suite, iso.byu.edu*. The space-group and Wyckoff
tables use spglib (A. Togo, K. Shinohara, I. Tanaka, arXiv:1808.01590) and the conventions of the International Tables for
Crystallography, Vol. A. The package also acknowledges the code provided by M-Cube Lab Member, Eric Montafur Morales for mcif file
generation. The phonon viewer reads the file formats of, and offers example data from, phononwebsite by H. Miranda (graphene, MoS2,
MoTe2), F. Paleari et al., PRL 122, 187401 (2018) (hBN) and M. Calandra and F. Mauri, PRL 106, 196406 (2011) (TiSe2); it bundles
three.js (MIT) and gifenc (MIT). This project was ideated by the repository owner, but completely written using GenAI tools.
The repository owner takes full responsibility for any errors in the package.
