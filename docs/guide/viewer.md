# Phonon viewer

A static web app for looking at phonon modes: open a phonopy `band.yaml` (or a phononwebsite `.json`), click a point on the
band structure, and the atoms move. It is published at <https://pravanop.github.io/DistortKit/> and runs **entirely in your
browser**: files you open are never uploaded.

## What it does

- Views along a, b, c, a\*, b\*, c\*, x, y, z or any `[uvw]` direction or `(hkl)` plane normal, with an axes gizmo that turns
  with the crystal; orthographic by default.
- Supercells fitted to the wavevector (the smallest supercell in which the wave is periodic), displacement arrows, bonds
  (and bond removal by element pair), element colours.
- Export to PNG (transparent background if you like), GIF, MP4/WebM video and extended XYZ, plus the band plot as PNG.
- Imaginary (unstable) modes are flagged, and a per-mode list shows each mode's species composition.
- A **Symmetry** section that, on request, works out each mode's irrep and the child space group it leads to, using
  DistortKit itself.

## The Symmetry section

Pick a mode, open **Symmetry** and press **Analyse this mode**. For a degenerate mode the symmetry is that of the whole
degenerate level, judged tightly (see [Degenerate levels](phonons.md#degenerate-levels)). The viewer reports the mode's irrep (X₂⁻, with its dimension
and the atoms it moves), the child space group that freezing it in leads to, whether the mode is unstable (only unstable
modes drive a transition), and the full list of child symmetries that irrep allows.

Nothing is uploaded and nothing needs installing. DistortKit's analysis is plain Python with numpy, so the page runs it with
[Pyodide](https://pyodide.org) (CPython compiled to WebAssembly) in a background thread. The first time, the browser
downloads the Python runtime and numpy (about 20 MB) from a CDN and keeps them. The soft mode at the X point of the example
takes a few seconds; an optical mode at Γ about 20 s. Points on symmetry lines or in general positions need a supercell too
large for this analysis and are reported as "not analysed", with the reason.

The same analysis is available from the command line, which suits many files or q-points: see [Symmetry of phonons](phonons.md).

## Run it locally

```bash
python3 viewer/tools/serve.py        # then open http://localhost:8123
```

ES modules need a web server (not `file://`); any static host works, including GitHub Pages.

## Conventions and limits

The phase convention (phonopy's eigenvectors include the atomic positions), the mass weighting, the tests and the known
limits are documented in the viewer's own README:
[`viewer/README.md`](https://github.com/Pravanop/DistortKit/blob/main/viewer/README.md). In brief: the structure shown is
the cell in the file (so fcc appears as a rhombohedral block), only phonopy `band.yaml` and phononwebsite JSON are read, and
the first symmetry analysis needs internet to fetch the Python runtime.

The idea and part of the data formats come from [phononwebsite](https://henriquemiranda.github.io/phononwebsite/)
(H. Miranda). This viewer is separate and not affiliated with it.
