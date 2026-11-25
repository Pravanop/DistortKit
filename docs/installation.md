# Installation

## One command

```bash
pip install git+https://github.com/Pravanop/DistortKit.git
distortkit --help
```

That installs everything DistortKit can do:

| Package | Used for |
|---|---|
| numpy | the analysis itself |
| pymatgen (and spglib) | giving a POSCAR **without symmetry information** explicit symmetry, automatically |
| matplotlib, Pillow | GIF animations |

Python 3.9 or newer. `python3 -m distortkit` does the same as the `distortkit` command.

## From a clone

```bash
git clone https://github.com/Pravanop/DistortKit
cd DistortKit
pip install .          # or `pip install -e .` if you want to edit the code
```

A clone also gives you the `examples/` folder that the guides and the [quickstart](quickstart.md) use. A plain `pip install`
does not install the examples.

## Check that it works

```bash
distortkit check examples/srtio3_cubic.json
```

```text
space group vs tolerance (A): 0.0001: Pm-3m (#221), 0.001: Pm-3m (#221), 0.01: Pm-3m (#221), ...
[INFO   ] no-symmetry-info: srtio3_cubic.json: no explicit symmetry operations in the file; symmetry is detected from the structure
[INFO   ] parent-ops: parent has 48 symmetry operations per primitive cell at tolerance 0.001 A
```

## Keeping the heavy packages in a separate environment

If you would rather not install pymatgen or matplotlib next to your other tools, create an environment that has them and
point DistortKit at it:

```bash
python3 -m venv ~/.venvs/distortkit
~/.venvs/distortkit/bin/pip install pymatgen matplotlib pillow
export DISTORTKIT_PYTHON=~/.venvs/distortkit/bin/python
```

DistortKit then runs its symmetrisation and rendering helpers in that interpreter. The search order is
`$DISTORTKIT_PYTHON`, `$DISTORTKIT_PMG_PYTHON`, the current interpreter, `~/.venvs/distortkit/bin/python`. Without pymatgen,
the built-in symmetry detector does the same job for structures that are already nearly symmetric.

## Irrep label tables

The standard irrep names (X5+, R4+, GM4-) come from two ISOTROPY data files that are bundled in the package. They are
optional: if they cannot be found, everything works and modes are named `irrep5` and so on. To use your own copy, set
`ISODATA=/path/to/folder` (the folder holding `data_isotropy.txt` and `data_irreps.txt`). See [Data tables](reference/tables.md).

## Troubleshooting

`pip` fails while installing pymatgen
: Upgrade pip first (`pip install --upgrade pip`). If it still fails, install DistortKit's other dependencies and let it fall
  back to the built-in symmetry detector, or keep pymatgen in a separate environment (above).

`distortkit: command not found`
: The scripts folder of your Python is not on `PATH`. Use `python3 -m distortkit` instead.

A GIF command says "animations need matplotlib and Pillow, which no known Python interpreter has"
: They live in another environment than the one running DistortKit, or are missing. Install them
  (`pip install matplotlib pillow`) or set `DISTORTKIT_PYTHON` as above.

A CIF is rejected
: DistortKit needs a CIF that lists its symmetry operations. See [Input files](guide/analyze.md#input-files).
