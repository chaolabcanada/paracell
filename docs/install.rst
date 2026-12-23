Installation
============

Prerequisites
-------------

Paracell requires Python 3.9 or newer (3.10–3.11 recommended). If you are running on an NVIDIA GPU, install PyTorch 2.0+ with CUDA support first following the `PyTorch installation guide <https://pytorch.org/get-started/locally/>`_. PyTorch 2.x native scaled dot-product attention (SDPA) and BF16 autocast are used automatically without requiring xFormers.

Main Installation
-----------------

1. Clone the repository:

   .. code-block:: bash

      git clone https://github.com/chaolabcanada/paracell.git
      cd paracell

2. Install Paracell:

   .. code-block:: bash

      # Base installation
      pip install -e .

      # Recommended: modern GPU backbones, Polars Parquet streaming, and batch correction
      pip install -e ".[v3]"

      # Development, testing, coverage, and docs
      pip install -e ".[v3,dev]"

Cellpose-SAM v4 (Optional)
--------------------------

Paracell installs ``cellpose==3.1.1.1`` by default for backward compatibility with existing Cellpose 3 models. To use Cellpose-SAM v4 (``seg_backend: cellpose_sam``), either install ``cellpose>=4`` in the active environment (native mode) or install it in a separate virtual environment and set ``segmentation_config.external_python`` to that environment's Python binary.

After Installation
------------------

- Run the CLI with ``paracell --help`` (see :doc:`cli`).
- Import the Python API with ``import paracell`` (see :doc:`guides/developer/index` and :doc:`api/index`).
- Run the test suite with ``pytest --cov=paracell``.
