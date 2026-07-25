"""Sphinx configuration for the AGREE documentation."""

from pathlib import Path
import sys


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))

project = "AGREE"
author = "CSUBioGroup"
copyright = "2026, CSUBioGroup"
release = "0.1.0"

extensions = [
    "myst_nb",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx_copybutton",
]

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

source_suffix = {
    ".rst": "restructuredtext",
    ".md": "myst-nb",
    ".ipynb": "myst-nb",
}

# Render stored notebook outputs without rerunning the AGREE workflow on RTD.
nb_execution_mode = "off"
nb_output_stderr = "remove"

autodoc_member_order = "bysource"
autodoc_typehints = "description"
autodoc_mock_imports = [
    "gensim",
    "networkx",
    "numpy",
    "pandas",
    "scipy",
    "sklearn",
]

html_theme = "sphinx_rtd_theme"
html_title = "AGREE Documentation"
html_theme_options = {
    "collapse_navigation": False,
    "navigation_depth": 3,
    "sticky_navigation": True,
}
