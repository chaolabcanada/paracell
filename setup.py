from setuptools import find_packages, setup

setup(
    name="paracell",
    version="0.1",
    packages=find_packages(),
    description="Paracell is a cell analysis pipeline that segments, extracts features and analyzes cells from raw microscopy data.",
    long_description=open('README.md').read(),
    long_description_content_type="text/markdown",
    author="Chao Lab",
    url="https://github.com/chaolabcanada/paracell",
    install_requires=[
        "BaSiCPy",
        "cellpose==3.1.1.1",
        "fastparquet",
        "fastremap",
        "jax",
        "mahotas",
        "matplotlib",
        "natsort",
        "numba",
        "numpy",
        "omegaconf",
        "opencv-python",
        "pandas",
        "plotly",
        "pycocotools",
        "pyarrow",
        "roifile",
        "scikit-image",
        "scikit-learn",
        "scipy",
        "seaborn",
        "segmentation-models-pytorch",
        "sqlalchemy",
        "tensorboard",
        "torch",
        "typer",
        "umap-learn",
        "xgboost",
        # For BaSiCPy since the latest version seems to install the
        # latest packages instead
        "gradient-free-optimizers==1.5.0",
        "hyperactive==4.4.0",
    ],
    entry_points={
        "console_scripts": [
            "paracell=paracell.cli:set_up_cli",
        ],
    },
    extras_require={
        "v3": [
            "polars",
            "timm",
            "huggingface-hub",
            "safetensors",
            "harmonypy",
        ],
        "dev": [
            "pytest",
            "pytest-cov",
            "sphinx",
            "furo",
            "graphviz",
            "sphinx-copybutton"
        ]
    },
    classifiers=[
        "Programming Language :: Python :: 3"
    ],
    python_requires='>=3.9',
)
