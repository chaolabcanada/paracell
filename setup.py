from setuptools import setup, find_packages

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
        "numpy",
        "opencv-python",
        "cellpose==3.1.1.1",
        "torch",
        "scikit-learn",
        "scikit-image",
        "typer",
        "omegaconf",
        "pandas",
        "matplotlib",
        "BaSiCPy",
        "tensorboard",
        "segmentation-models-pytorch",
        "mahotas",
        "pycocotools",
        "plotly",
        "harmonypy",
        "seaborn",
        "pyarrow",
        "fastparquet",
        "xgboost",
        "umap-learn",
        "natsort",
        "numba",
        "scipy",
        "roifile",
        "fastremap",
        "jax"
    ],
    entry_points={
        "console_scripts": [
            "paracell=paracell.cli:set_up_cli",
        ],
    },
    extras_require={
        "dev": [
            "pytest",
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