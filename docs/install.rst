Installation
============

Prerequisites
-------------

Paracell supports **Python 3.9+** (3.10–3.12 recommended). On NVIDIA GPUs, install PyTorch 2.0+ with CUDA support first via the `PyTorch installation guide <https://pytorch.org/get-started/locally/>`_. PyTorch 2.x native scaled dot-product attention (SDPA) and BF16 autocast are used automatically without requiring xFormers.

Install Paracell
----------------

.. tab-set::

   .. tab-item:: PyPI (Recommended)

      .. code-block:: bash

         # Core pipeline (segmentation, classical features, Parquet I/O, CLI)
         pip install paracell

         # Recommended: GPU vision foundation models + streaming Polars aggregation
         pip install "paracell[v3]"

         # Install every optional extra (includes GPL-3.0 harmonypy)
         pip install "paracell[all]"

   .. tab-item:: From Source (Editable)

      .. code-block:: bash

         git clone https://github.com/chaolabcanada/paracell.git
         cd paracell
         pip install -e ".[v3,dev]"

Optional Feature Extras
-----------------------

Install only the optional capabilities you need—or combine them (for example, ``pip install "paracell[v3,illumcor]"``):

.. list-table::
   :header-rows: 1
   :widths: 18 52 30

   * - Extra
     - Enables
     - License Note
   * - ``[v3]``
     - Vision foundation models (``timm``, ``huggingface-hub``, ``safetensors``) and streaming ``polars`` Parquet aggregation
     - Permissive (Apache-2.0 / MIT)
   * - ``[illumcor]``
     - BaSiCPy illumination correction (``BaSiCPy``, ``jax``)
     - Permissive (MIT / Apache-2.0)
   * - ``[train]``
     - Cellpose training, COCO metrics, ROI export, TensorBoard
     - Permissive (BSD / Apache-2.0)
   * - ``[analysis]``
     - Interactive UMAP / Plotly / Seaborn / XGBoost notebooks
     - Permissive (BSD / MIT / Apache-2.0)
   * - ``[harmony]``
     - Harmony iterative batch integration (``harmonypy``)
     - ``GPL-3.0-or-later``
   * - ``[all]``
     - Installs ``v3``, ``illumcor``, ``train``, ``analysis``, and ``harmony`` together
     - Includes ``GPL-3.0-or-later`` ``harmonypy``
   * - ``[dev]``
     - Testing, coverage, linting, and packaging (``pytest``, ``ruff``, ``build``, ``twine``)
     - Development only
   * - ``[docs]``
     - Building Sphinx documentation (``sphinx``, ``furo``, ``sphinx-design``, ``sphinx-copybutton``)
     - Development only

Cellpose-SAM v4 (Optional)
--------------------------

Paracell installs ``cellpose>=3.1.1.1,<4`` by default for backward compatibility with existing Cellpose 3 models. To use Cellpose-SAM v4 (``seg_backend: cellpose_sam``), choose either mode:

.. tab-set::

   .. tab-item:: Native Environment

      Install ``cellpose>=4`` in the active environment and set ``seg_backend: cellpose_sam`` in your YAML config.

   .. tab-item:: Isolated Worker Environment

      Keep Cellpose 3 in your primary environment, install ``cellpose>=4`` in a separate virtual environment, and point ``segmentation_config.external_python`` to that environment's Python binary. Paracell manages the persistent worker subprocess automatically.

Verify Installation
-------------------

.. code-block:: bash

   paracell --help
   python -c "import paracell; print(paracell.__version__)"

Next Steps
----------

- Run your first plate using the :doc:`Analysis Guide <guides/analysis/index>` or :doc:`CLI Reference <cli>`.
- Scale across GPUs or Slurm nodes with :doc:`Multi-GPU and Slurm Sharding <hpc_slurm>`.
- Explore the :doc:`Developer Guide <guides/developer/index>` and :doc:`Python API Reference <api/index>`.
