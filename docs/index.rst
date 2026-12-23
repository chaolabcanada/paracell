:hide-toc:

.. container:: paracell-hero-banner

   .. image:: _static/banner.png
      :alt: Paracell — GPU-Accelerated Morphological Profiling across 5-channel fluorescence microscopy

Paracell
========

.. rst-class:: paracell-lead

   GPU-accelerated morphological profiling for high-content fluorescence microscopy plates. Combine instance segmentation, vectorized classical descriptors, vision foundation models, constant-memory Parquet aggregation, inductive batch correction, and zero-label multi-modal feature fusion in one reproducible Python package and CLI.

.. container:: paracell-cta-row

   .. button-ref:: install
      :color: primary

      Get Started →

   .. button-ref:: api/index
      :color: primary
      :outline:

      API Reference

   .. button-link:: https://github.com/chaolabcanada/paracell
      :color: primary
      :outline:

      GitHub Repository

   .. button-link:: https://pypi.org/project/paracell/
      :color: primary
      :outline:

      PyPI v0.3.0

Quick Install
-------------

.. tab-set::

   .. tab-item:: Core (PyPI)

      .. code-block:: bash

         pip install paracell

   .. tab-item:: GPU Foundation Models (Recommended)

      .. code-block:: bash

         pip install "paracell[v3]"

   .. tab-item:: Full Feature Set

      .. code-block:: bash

         pip install "paracell[all]"

      .. note::

         The ``[all]`` extra includes ``harmonypy`` (``GPL-3.0-or-later``). All other extras use permissive BSD/MIT/Apache-2.0 licenses.

Explore the Documentation
-------------------------

.. grid:: 1 2 2 3
   :gutter: 3

   .. grid-item-card:: Installation & Extras
      :link: install
      :link-type: doc
      :shadow: none

      Install from PyPI or source, configure CUDA PyTorch, choose optional feature extras, and set up Cellpose-SAM v4.

   .. grid-item-card:: Analysis Guide
      :link: guides/analysis/index
      :link-type: doc
      :shadow: none

      End-to-end plate profiling workflow covering illumination correction, segmentation, feature extraction, and aggregation.

   .. grid-item-card:: Developer Guide
      :link: guides/developer/index
      :link-type: doc
      :shadow: none

      Use Paracell's Python API directly for FOV manipulation, custom segmentors, plotting galleries, and batch pipelines.

   .. grid-item-card:: CLI & YAML Config
      :link: cli
      :link-type: doc
      :shadow: none

      Run ``paracell analyze``, ``train``, ``eval``, ``pseudolabel``, and metadata utilities from YAML configuration files.

   .. grid-item-card:: Multi-GPU & Slurm
      :link: hpc_slurm
      :link-type: doc
      :shadow: none

      Deterministic FOV sharding across GPUs and cluster nodes with isolated Parquet shards and merge validation.

   .. grid-item-card:: Python API Reference
      :link: api/index
      :link-type: doc
      :shadow: none

      Full module documentation for segmentation, feature backbones, batch correction, fusion, I/O, and streaming utilities.

Core Capabilities
-----------------

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - Stage
     - Supported Backbones & Methods
   * - **Segmentation**
     - Cellpose 3 (default 2-channel & custom 3-channel GFP models) and Cellpose-SAM v4 (native or isolated environment worker).
   * - **Classical Features**
     - Vectorized GPU shape, boundary, and multi-channel intensity descriptors plus Haralick texture features.
   * - **Vision Foundation Models**
     - Channel-agnostic single-cell encoders (OpenPhenom, DINOv2, DINOv3, SubCell) and full-FOV spatial encoders (DINOv2/v3, SAM 2/3, Cellpose-SAM).
   * - **Streaming Aggregation**
     - Constant-memory Polars + PyArrow Parquet streaming for plate-scale cell tables without loading plates into RAM.
   * - **Batch Correction & Fusion**
     - Inductive CORAL, TVN, and ZCA sphering fit on negative controls (plus optional Harmony) and zero-label multi-modal fusion.

.. container:: paracell-attribution

   Developed by **David Nguyen** and the `Chao Lab <https://chaolabcanada.github.io/chaolab/>`_ at **Sunnybrook Research Institute**, Toronto, Canada.

   *In memory of Dr. Jesse Chao.*

.. toctree::
   :maxdepth: 2
   :caption: Getting Started
   :hidden:

   install
   cli
   config

.. toctree::
   :maxdepth: 2
   :caption: User Guides
   :hidden:

   guides/analysis/index
   guides/developer/index
   hpc_slurm

.. toctree::
   :maxdepth: 2
   :caption: Data & Reference
   :hidden:

   dataset/index
   api/index
