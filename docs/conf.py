# Configuration file for the Sphinx documentation builder.

import os
import sys

sys.path.insert(0, os.path.abspath(".."))

# -- Project information -----------------------------------------------------

project = "Paracell"
copyright = "2024-2026, David Nguyen and Chao Lab, Sunnybrook Research Institute"
author = "David Nguyen and Chao Lab"
release = "0.3.0"

# -- General configuration ---------------------------------------------------

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx_copybutton",
]

autodoc_mock_imports = [
    "basicpy",
    "cellpose",
    "cv2",
    "harmonypy",
    "huggingface_hub",
    "jax",
    "joblib",
    "mahotas",
    "matplotlib",
    "natsort",
    "numpy",
    "omegaconf",
    "pandas",
    "polars",
    "pyarrow",
    "pycocotools",
    "safetensors",
    "scipy",
    "skimage",
    "sklearn",
    "sqlalchemy",
    "timm",
    "torch",
    "torchvision",
    "tqdm",
    "typer",
    "yaml",
]

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

# -- Options for HTML output -------------------------------------------------

html_show_sourcelink = True
html_title = f"Paracell v{release}"
html_theme = "furo"
html_theme_options = {}
html_static_path = ["_static"]
html_css_files = ["style.css"]
