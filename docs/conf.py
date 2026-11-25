"""Sphinx configuration for the DistortKit documentation."""
import os
import shutil
import sys
from importlib.metadata import version as _version

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)        # _clidocs.py

project = "DistortKit"
author = "Pravan Omprakash"
copyright = "2026, Pravan Omprakash"
release = _version("distortkit")
version = ".".join(release.split(".")[:2])

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx_copybutton",
    "sphinx_design",
    "sphinxarg.ext",
]

source_suffix = {".md": "markdown", ".rst": "restructuredtext"}
master_doc = "index"
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

# Markdown
myst_enable_extensions = ["colon_fence", "deflist"]
myst_heading_anchors = 3

# API reference from the docstrings (Google style)
autodoc_default_options = {"members": True, "show-inheritance": True, "member-order": "bysource"}
autodoc_preserve_defaults = True
napoleon_google_docstring = True
napoleon_numpy_docstring = False
napoleon_use_ivar = True

# HTML
html_theme = "furo"
html_title = "DistortKit"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_theme_options = {
    "source_repository": "https://github.com/Pravanop/DistortKit/",
    "source_branch": "main",
    "source_directory": "docs/",
    "light_css_variables": {"color-brand-primary": "#1f6f78", "color-brand-content": "#1f6f78"},
    "dark_css_variables": {"color-brand-primary": "#5fc2cc", "color-brand-content": "#5fc2cc"},
}
copybutton_prompt_text = r"^\$ "
copybutton_prompt_is_regexp = True

# example animations used on the guide pages are copied from examples/ at build time (not stored twice in the repository)
GALLERY = {
    "polar_01_GM2-.gif": "polar_mode.gif",
    "polar_half_arrows_viewB_01_GM2-.gif": "polar_mode_arrows.gif",
}


def _copy_gallery(app, config):
    out = os.path.join(HERE, "_static", "gallery")
    os.makedirs(out, exist_ok=True)
    for src, dst in GALLERY.items():
        path = os.path.join(ROOT, "examples", "hfo2", "animations", src)
        if os.path.exists(path):
            shutil.copy(path, os.path.join(out, dst))


def setup(app):
    app.connect("config-inited", _copy_gallery)
