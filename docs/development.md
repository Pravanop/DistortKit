# Development

## Layout

```text
distortkit/       the package
  tables/         the data tables (see Reference > Data tables)
docs/             this documentation (Sphinx)
examples/         structures, analyses and outputs used by the guides and the tests
tests/            unit tests (unittest)
tools/            table builders and verifiers, CI helpers
viewer/           the web phonon viewer (static site, Node tests)
```

## Running the tests

```bash
pip install -e .
python -m unittest discover -s tests                      # about 2.5 minutes
DISTORTKIT_SLOW=1 python -m unittest discover -s tests    # also all 230 space groups, a 64-cell k-point, the hafnia common-parent table
node --test viewer/tests/viewer.test.mjs                  # the viewer's tests (need only Node.js)
```

The suite includes independent-geometry checks (a rigid octahedron rotation built from plain geometry), all six isotropy subgroups
of the tilt irrep, the invariants against the Molien formula, the 230 space groups and 1731 Wyckoff positions, pymatgen and
built-in symmetrisation, the POSCAR-without-symmetry pipeline, the phonon symmetry against spglib, the CLI, and the Python
examples in these docs. Tests that need pymatgen or spglib skip themselves when they are not available.

## Building the documentation

```bash
pip install -e ".[docs]"
sphinx-build -W -b html docs docs/_build/html      # -W turns warnings into errors, as in CI
python -m http.server --directory docs/_build/html 8000
```

The API reference is built from the docstrings (Google style: `Args:`, `Returns:`, `Attributes:`). When you add a public function
or class, give it a docstring. The Python code blocks of the [Python guide](guide/python.md) are executed by
`tests/test_readme.py`, so they cannot go stale.

## Continuous integration

| Workflow | When | Does |
|---|---|---|
| `tests.yml` | every push and pull request | the unit tests on Python 3.9, 3.11 and 3.12; the viewer tests; a documentation build with warnings as errors. A failing test is reported as an annotation on the run page |
| `pages.yml` | pushes to `main` that touch the viewer, the package or the docs | tests the viewer, builds the docs, and publishes both to GitHub Pages: the viewer at the site root and these docs under `/docs/` |

Publishing needs the repository setting **Settings → Pages → Build and deployment → Source: GitHub Actions**, set once.

## Conventions for code

- Keep the analysis in numpy; heavy optional work (pymatgen, matplotlib) runs in a subprocess found by `external.find_python_with`.
- Public functions and classes have a docstring. Dataclass fields are documented in the class docstring under `Attributes:`.
- Every statement in the documentation that quotes output should come from running the command.
- Tests: add a test for a bug when you fix it.

## Releasing

The version is in `pyproject.toml`. Update the [changelog](changelog.md), then tag `vX.Y.Z` on `main`.
