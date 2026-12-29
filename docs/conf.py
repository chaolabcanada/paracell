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
    "sphinx.ext.intersphinx",
    "sphinx_copybutton",
    "sphinx_design",
]

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "pandas": ("https://pandas.pydata.org/docs/", None),
    "torch": ("https://docs.pytorch.org/docs/stable/", None),
}

copybutton_prompt_text = r">>> |\.\.\. |\$ "
copybutton_prompt_is_regexp = True

autodoc_member_order = "bysource"
autodoc_typehints = "description"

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
    "mpl_toolkits",
    "natsort",
    "numpy",
    "omegaconf",
    "pandas",
    "polars",
    "pyarrow",
    "pycocotools",
    "questionary",
    "rich",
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

html_show_sourcelink = False
html_title = f"Paracell {release}"
html_favicon = "_static/favicon.svg"
html_theme = "furo"
html_static_path = ["_static"]
html_css_files = [
    "vendor/asciinema-player.css",
    "style.css",
]
html_js_files = [
    ("vendor/asciinema-player.min.js", {"defer": "defer"}),
    ("asciinema-init.js", {"defer": "defer"}),
]

pygments_style = "friendly"
pygments_dark_style = "github-dark"

html_theme_options = {
    "light_logo": "logo-light.svg",
    "dark_logo": "logo-dark.svg",
    "sidebar_hide_name": True,
    "navigation_with_keys": True,
    "top_of_page_buttons": ["view", "edit"],
    "source_repository": "https://github.com/chaolabcanada/paracell/",
    "source_branch": "main",
    "source_directory": "docs/",
    "light_css_variables": {
        "color-brand-primary": "#B40000",
        "color-brand-content": "#991B1B",
        "color-brand-visited": "#7F1D1D",
        "color-background-primary": "#FFFFFF",
        "color-background-secondary": "#F8FAFC",
        "color-background-hover": "#F1F5F9",
        "color-background-border": "#E2E8F0",
        "color-foreground-primary": "#0F172A",
        "color-foreground-secondary": "#334155",
        "color-foreground-muted": "#64748B",
        "color-foreground-border": "#CBD5E1",
        "color-sidebar-background": "#F8FAFC",
        "color-sidebar-background-border": "#E2E8F0",
        "color-sidebar-link-text--top-level": "#0F172A",
        "color-sidebar-item-background--current": "#FEF2F2",
        "color-sidebar-item-background--hover": "#F1F5F9",
        "color-code-background": "#F8FAFC",
        "color-inline-code-background": "#F1F5F9",
        "color-admonition-background": "#F8FAFC",
        "font-stack": "'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif",
        "font-stack--monospace": "'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace",
        "font-stack--headings": "'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif",
    },
    "dark_css_variables": {
        "color-brand-primary": "#F87171",
        "color-brand-content": "#FCA5A5",
        "color-brand-visited": "#F87171",
        "color-background-primary": "#0B0F17",
        "color-background-secondary": "#111827",
        "color-background-hover": "#1E293B",
        "color-background-border": "#1F2937",
        "color-foreground-primary": "#F1F5F9",
        "color-foreground-secondary": "#CBD5E1",
        "color-foreground-muted": "#94A3B8",
        "color-foreground-border": "#334155",
        "color-sidebar-background": "#0E1420",
        "color-sidebar-background-border": "#1F2937",
        "color-sidebar-link-text--top-level": "#F8FAFC",
        "color-sidebar-item-background--current": "rgba(248, 113, 113, 0.14)",
        "color-sidebar-item-background--hover": "rgba(148, 163, 184, 0.10)",
        "color-code-background": "#111827",
        "color-inline-code-background": "#1E293B",
        "color-admonition-background": "#111827",
    },
    "footer_icons": [
        {
            "name": "GitHub",
            "url": "https://github.com/chaolabcanada/paracell",
            "html": (
                '<svg stroke="currentColor" fill="currentColor" stroke-width="0" viewBox="0 0 16 16">'
                '<path fill-rule="evenodd" d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 '
                "0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 "
                "1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 "
                "0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 "
                "1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 "
                "3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 "
                '8.013 0 0 0 16 8c0-4.42-3.58-8-8-8z"></path></svg>'
            ),
            "class": "",
        },
        {
            "name": "PyPI",
            "url": "https://pypi.org/project/paracell/",
            "html": (
                '<svg stroke="currentColor" fill="none" stroke-width="1.6" viewBox="0 0 24 24">'
                '<path stroke-linecap="round" stroke-linejoin="round" '
                'd="M21 7.5l-9-5.25L3 7.5m18 0l-9 5.25m9-5.25v9l-9 5.25M3 7.5l9 5.25M3 7.5v9l9 5.25m0-9v9"/>'
                "</svg>"
            ),
            "class": "",
        },
    ],
}
